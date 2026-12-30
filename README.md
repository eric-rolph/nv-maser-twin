# NV Maser "Tricorder" digital twin

Physics simulations of two instruments that do not exist yet:

- **A hand-guided probe** that rests on the skin and measures the tissue below it by magnetic resonance, from one side. It is designed to tell tissue types apart down to 15 mm, and to measure how much signal comes back down to 20 mm.
- **A room-temperature diamond maser** in its own case. A maser is a laser for microwaves.

"NV" stands for nitrogen-vacancy, the defect in diamond that the maser uses. "Tricorder" is the nickname of the probe.

> [!IMPORTANT]
> **Nothing has been built or measured.** Every number here is a model result, an engineering estimate or comes from published work. This is research, not a medical device. No part of it may touch a person before the checks in section 10.3 of the [design basis](docs/design-basis/DESIGN_BASIS.md), the document that holds every requirement, have been passed and recorded.

## The design changed in December 2026

The first concept put the maser inside the probe. An audit and a new design study showed that this cannot work:

- At 50 mT the pumped diamond absorbs the 1.47 GHz signal instead of amplifying it.
- Most of the noise comes from the coil and the body. No better amplifier can raise the signal-to-noise ratio by more than 2 to 12% over the planned transistor preamplifier.

The design now has three units:

| Unit | What it does |
|---|---|
| **Head** | The part that touches the skin: a plate of 64 stock magnet cubes, a coil that sends and receives, and a transistor preamplifier |
| **Base unit** | On a 2 m cable: the console that sends the pulses and records the echoes, the transmitter, the amplifiers for the position coils, and the power supplies |
| **Maser module** | A separate experiment that stands at least 3.2 m from the head and does not help the images. It is meant to amplify microwaves at 9.800 GHz in a field of 452.10 mT. Whether it reaches useful gain stays uncertain until the diamond is measured |

## What the design study expects

| Question | Answer |
|---|---|
| How long does one measurement take? | 0.48 s at 5 mm depth, 2.5 s at 10 mm, 14 s at 15 mm and 92 s at 20 mm. That is one depth in a patch of muscle 15 mm wide and 2 mm thick, until the signal is 20 times the noise. Telling tissue types apart takes about twice as long. These times assume a 100 W transmitter that has not been found yet |
| What can it tell apart? | Fat, muscle and free fluid down to 15 mm. At 20 mm it sees how much signal comes back, not which tissue it is |
| How fine is the detail? | The measured layer is about 1 mm thick at its centre, but it is bowl-shaped: at 10 mm depth it mixes tissue from about 3.5 mm of depth. The probe sees a patch 25 to 30 mm wide |
| What can it not do? | Make a picture within seconds, look deeper than 20 mm, or diagnose torn tendons, fractures or a collapsed lung |
| What does the head weigh? | 1.59 kg by the parts list, against a limit of 1.60 kg. Our own checks add what the list leaves out and get 1.65 to 1.70 kg |
| Can the maser's magnet be made even enough? | In the model, yes. After fine adjustment the field over the diamond is even to 3 µT (rms), about 7 parts in a million, in 98 to 99.5% of the simulated magnets. That holds with the diamond exactly on the spot where the field was mapped: 0.2 mm off along the field it is about 99%, 0.5 mm off about 84% ([study S15](studies/validation/S15_magnet_xa/README.md)) |

The measurement times depend on the absolute signal strength, the least certain number of the head. Published probes measured between about as much as the model says and several times more, depending on how their papers are read.

## Known problems

- **The head gets too warm.** The surface that touches the skin must stay at or below 41 °C. At 1.0 W of radio power, which the 20 mm depth needs, the model settles at 41 to 42 °C with a solid front and at up to 44.2 °C with a hollow one, in a 25 °C room ([study S09](studies/validation/S09_head_thermal/README.md)). Faults are worse: about 45 °C after the transmitter sticks on for one second, and 57 to 68 °C after a position-coil amplifier sticks at 10 A for a minute. The circuits that must stop this are not designed yet.
- **A cooler front is proposed, not decided.** It settles at 38.2 °C in the same model. It is on the branch [`advance/pkg-basis-update-2a`](https://github.com/eric-rolph/nv-maser-twin/tree/advance/pkg-basis-update-2a), has not been reviewed and is not part of the design basis.
- **The 20 mm depth uses a forbidden frequency.** Each depth has its own radio frequency, and this one transmits at 2.186 MHz. US rules prohibit industrial, scientific and medical equipment from operating between 2.170 and 2.194 MHz, a safety, search and rescue band ([47 CFR 18.303](https://www.law.cornell.edu/cfr/text/47/18.303)). Whether to move this depth to another frequency or to drop it is not decided.
- **Most studies belong to the previous issue of the design basis.** The current issue, DB-2026-12-29-R1, corrected many numbers. Three of the fifteen studies have been run for it: the jig of the maser magnet (S21) and the two that check the design basis itself (S22, S23). The other twelve are marked "stale" until they are adapted and run again.
- **Many requirements are not met or not tested yet.** Where a study found one not met, its `waivers.json` says why and what should change.
- **Important simulations are missing.** Among them are a complete scan from pulse to picture, telling tissue types apart, movement during a scan, and for the maser its resonator in three dimensions, gain and noise, pump light and heat, and the control loop that keeps its field constant.
- **No outside expert has checked this work.** The reviews named in the documents are internal to the project.

Do not build from this. The magnets crush fingers, the coil circuit sees more than 300 V during a pulse, and the maser is pumped with dangerous laser light. The [hardware repository](https://github.com/eric-rolph/nv-maser-hardware#safety) lists the hazards.

## Try it

You need Python 3.11 or newer. The installation is large because it brings PyTorch; [Contributing](CONTRIBUTING.md) shows a smaller one for Linux.

```bash
git clone https://github.com/eric-rolph/nv-maser-twin.git
cd nv-maser-twin
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,sim]"
```

```bash
python -m nv_maser.basis show                  # the design basis in brief
python -m nv_maser.basis show REQ-SAF-001      # one requirement, its limits and what verifies it
python -m nv_maser.results verify              # the state of every study
python studies/validation/S25_budgets/run.py   # the mass and power budget, in a few seconds
```

`verify` ends with an error as long as studies are stale. "Pass with waivers" does not mean passed: it means that a requirement is not met and the reason is written down.

To run a study as it was recorded, name the issue it was computed for:

```bash
export NV_MASER_STUDY_BASIS=studies/design_basis/_chief/first_issue/design_basis.yaml
python studies/validation/S10_head_structure/run.py
```

Each study has a README with its method, its checks and what it means for the design. The slow ones take a `--quick` option. A run overwrites the committed results and figures of that study; `git restore` brings them back.

## Find your way

| What you want | Where it is |
|---|---|
| Every decision, requirement and risk | [Design basis](docs/design-basis/DESIGN_BASIS.md), with the same numbers for programs in [design_basis.yaml](docs/design-basis/design_basis.yaml) |
| The simulations, one folder each | [studies/validation/](studies/validation/README.md) |
| Why the first concept failed | [Audit of 28 December 2026](docs/audit/2026-12-28/AUDIT.md) |
| Why something was decided | [Decision records](docs/adr/) |
| What is done and what comes next | [Rebuild plan](docs/design-basis/REBUILD_PLAN.md), a long working document that opens with a summary |
| Drawings, circuit boards and parts lists | [nv-maser-hardware](https://github.com/eric-rolph/nv-maser-hardware) |

## The older code

The controller that evens out the magnetic field, its training scripts and the web server were written for the first concept. They still run (the web server needs `pip install -e ".[api]"`) and have tests, some of which mark known defects. Their numbers describe a device that will not be built. [Results](docs/RESULTS.md) and [Architecture](docs/ARCHITECTURE.md) document them, and [tests/known_legacy/](tests/known_legacy/README.md) lists the old physics, learning and script modules and what will happen to each.

## Contribute

[Contributing](CONTRIBUTING.md) has the commands for the checks and explains the rules. Numbers come from the design basis. A solver is checked before its results are used. A requirement that is not met is reported as not met; nobody changes a model or a limit to make it pass.

## License

[MIT](LICENSE)
