# NV Maser "Tricorder" digital twin

> [!WARNING]
> **This page is superseded (note of 2026-12-29).** It describes the retired 50 mT, 1.47 GHz concept with the maser inside the probe, and the numbers below belong to that concept. The design basis, [DESIGN_BASIS.md](docs/design-basis/DESIGN_BASIS.md), replaces it (decision record: [ADR-035](docs/adr/ADR-035-design-basis-rebaseline.md)). In the basis the imaging instrument is a single-sided NMR probe with a conventional receiver, and the maser is not in the imaging path: it is a separate research module at 452.10 mT and 9.800 GHz that cannot improve the imaging signal-to-noise ratio. At 50 mT the optically pumped level is the lower level of the 1.47 GHz line, so the maser described below would absorb, not amplify. Nothing has been built or measured; the numbers of the basis are also model and literature values.

A computer simulation of the core of a handheld MRI probe: a diamond microwave amplifier (a maser) that only works in a very even magnetic field, and the controller that keeps the field even.

`Python 3.10+` `PyTorch` `FastAPI` `Tests: 2,787`

> [!IMPORTANT]
> **Everything in this repo is simulated.** It holds no measurements from a real magnet, laser or maser, and nothing has been imaged. Every field, signal and yield figure is a model result. This is a research project, not a medical device.

## Two repos, one instrument

| What you want | Where it is | State |
|---|---|---|
| Physics models, shimming controller, target specs | This repo | Runs today, simulation only |
| Magnet and cavity drawings, circuit designs, firmware, parts lists, build plan | [nv-maser-hardware](https://github.com/eric-rolph/nv-maser-hardware) | Design files. It records no built part and no measurement yet |

Before you turn any number here into a real part, read the [safety notes in the hardware repo](https://github.com/eric-rolph/nv-maser-hardware#safety). The design uses a Class 4 laser and strong magnets.

New to the terms?

- **Maser:** a laser for microwaves. This one would amplify a very faint MRI signal at room temperature.
- **NV centre:** a nitrogen atom next to a gap in a diamond's crystal. Green light prepares these spots to amplify.
- **Halbach array:** a ring of magnets arranged so that the field inside is strong and even. Here it is 50 mT.
- **Shimming:** small coil currents that cancel what is left of the unevenness.

## Quick start

```bash
git clone https://github.com/eric-rolph/nv-maser-twin.git
cd nv-maser-twin
pip install -e ".[dev,api]"      # or: make install
```

Ask the model a question. This needs no training:

```bash
# How often does a 16-segment magnet get even enough after shimming?
python scripts/halbach_tolerance_study.py --segments 16
```

Train the controller, check it, then serve it:

```bash
python -m nv_maser train         # saves checkpoints/best.pt
python -m nv_maser evaluate      # field error before and after correction
python -m nv_maser serve         # then open http://localhost:8000/ui
```

> [!WARNING]
> **Train before you serve.** Without `checkpoints/best.pt` the server still starts, reports `model_loaded: true`, and answers `/shim` with currents from an untrained network. Never pass those to real coils.

`--config`, `--device`, `--arch`, `--epochs` and `--samples` go **before** the command: `python -m nv_maser --arch mlp train`.

## Baselines and buildability

The maser stops working when the field varies by more than about 11.4 µT (227 ppm of 50 mT), measured as a standard deviation. The project's own target is tighter: under 100 ppm. This is what the model says about getting there:

| Question | Answer from the simulation |
|---|---|
| Can a real magnet be shimmed into range? | With magnets sorted to ±0.5%, 76% of 50 simulated 3D builds got there. With ±1% it was 20% |
| Does it stay in range when things drift? | 89% of a 200 ms run with heat, hum and stray fields. Without shimming, 0% |
| Does a microwave cavity fit and work? | Two designs fit the 38 mm bore, but one leaves no room for the shim coils. Neither reaches the Q₀ ≥ 10,000 target. Both pass threshold at 10 ppm NV⁻ |
| Does the neural network help? | Not so far. A simple least-squares solver does as well and is much faster |
| Can the default training task be won? | No. Its disturbances are about 350 times larger than the limit, so no controller reaches masing |

The typical well-sorted 3D build ends at about 8.4 µT (168 ppm), so the 100 ppm target is not met yet.

[All results, with conditions and commands →](docs/RESULTS.md)

## Common tasks

| Task | Command |
|---|---|
| Train another network | `python -m nv_maser --arch lstm --epochs 100 --samples 20000 train` |
| Compare learning rates and networks (9 runs) | `python scripts/run_sweep.py --epochs 5` |
| Look at past training runs | `python scripts/show_experiments.py --run-id 1` |
| Build the training data first | `python -m nv_maser dataset --num-samples 50000 --cache-dir dataset_cache/` |
| Train with reinforcement learning (PPO, recommended) | `python scripts/train_ppo.py --timesteps 50000 --arch cnn --seed 42` |
| Train the simpler REINFORCE baseline | `python scripts/train_rl.py --episodes 500 --arch cnn --steps 50 --seed 42` |
| Train for 16 Hall sensors | `python scripts/train_sensor_controller.py` |
| Compare all controllers | `python scripts/eval_baseline.py` |
| Export to ONNX (needs the `onnx` extra) | `python -m nv_maser export --output checkpoints/model.onnx --opset 17` |
| Watch the live desktop demo (needs the `viz` extra) | `python -m nv_maser demo` |

Export also accepts a missing checkpoint and then writes an untrained network, so train first. Runs are logged to `experiments/runs.db`, a local SQLite file.

### Change the settings

Every parameter is in `SimConfig`, and [config/default.yaml](config/default.yaml) lists the defaults. Put only what you want to change in your own file:

```yaml
# my_config.yaml
model:
  architecture: lstm
training:
  epochs: 100
  learning_rate: 5e-4
  auto_export_onnx: true        # export ONNX automatically after training
coils:
  num_coils: 16
```

```bash
python -m nv_maser --config my_config.yaml train
python scripts/train_rl.py --config my_config.yaml
```

### Use a measured magnet

The twin can train on a measured field map instead of the simulated one. This is how data from the hardware repo would come back.

```bash
# 1. Export the simulated map as a reference
python -m nv_maser fieldmap --output calibration/reference_map.npz

# 2. Measure the real magnet and save it in the same format
#    (see nv-maser-hardware/calibration/FORMAT.md)

# 3. Point the twin at the measured map
python -m nv_maser --config my_config.yaml train
```

```yaml
# my_config.yaml
calibration:
  reference_map_path: path/to/measured_map.npz
```

The map's nominal field must be within 5% of `field.b0_tesla`. It is resampled if its grid differs. Compare two maps with `nv_maser.calibration.compare_maps`.

### Test a trained policy in the closed loop

```python
from nv_maser.rl.bridge import validate_policy_closed_loop

summary = validate_policy_closed_loop(
    "checkpoints/rl/best_ppo.pt",
    duration_us=100_000,
    policy_type="ppo",
)
print(summary)  # mean_variance, mean_gain_budget, masing_fraction, ...
```

### Call the controller over HTTP

`POST /shim` takes a 64×64 field map in tesla and returns eight coil currents in amps. The server listens on `127.0.0.1` unless you pass `--host`. **It has no password by default.** Set `NV_MASER_API_KEY` before you open it to a network:

```bash
NV_MASER_API_KEY=choose-a-key python -m nv_maser serve --host 0.0.0.0 --port 9000
```

[Every endpoint and field →](docs/ARCHITECTURE.md#api-endpoints)

## How it works

1. **Magnet:** a permanent Halbach array gives a 50 mT field with realistic errors.
2. **Disturbance:** spatial harmonics, mains hum, spikes, slow drift and thermal noise.
3. **Maser:** NV spins, optical pumping, heating, cavity threshold and gain.
4. **Controller:** a CNN, MLP or LSTM reads the field and picks the coil currents.
5. **Closed loop:** sensor, controller, DAC, coils and field, stepped through time.
6. **Signal chain:** the resulting signal-to-noise budget, end to end.

If audio is more familiar than magnets:

| In audio | Here | In the code |
|---|---|---|
| Pure sine wave | Base field B₀ from the Halbach array | `FieldEnvironment.base_field` |
| Noise | External interference | `DisturbanceGenerator` |
| Auto-Tune plugin | Trained shimming controller | `ShimController` (CNN/MLP/LSTM) |
| Inverted control signal | Corrective coil currents | Model output → coil superposition |
| Flat output waveform | Even net field | `FieldUniformityLoss` → 0 |
| Game environment | Reinforcement-learning task | `ShimmingEnv` (gym-style, no gym dependency) |
| Self-learning DJ | Policy trained with PPO | `PPOTrainer` + `ActorCritic` |
| Feedback loop monitor | Closed-loop time-stepper | `ClosedLoopSimulator` |

## Find the right document

| Question | Document |
|---|---|
| What did the simulations find? | [Results](docs/RESULTS.md) |
| How is the code laid out, and what does the server return? | [Architecture](docs/ARCHITECTURE.md) |
| Why was something built this way? | [34 decision records](docs/adr/) |
| What is the probe meant to become? | [Probe architecture draft](docs/research/handheld-maser-probe-architecture.md), which still needs expert physics review |
| Which papers is the physics based on? | [Review of four papers](docs/research/four_papers_analysis.md) |
| How do I contribute? | [Contributing](CONTRIBUTING.md) |
| What changed? | [Changelog](CHANGELOG.md) |

Good first decision records: [controller choice](docs/adr/ADR-001-controller-architecture.md), [REST server](docs/adr/ADR-002-api-design.md), [reinforcement-learning task](docs/adr/ADR-003-rl-environment-design.md), [LSTM controller](docs/adr/ADR-004-temporal-controller-lstm.md), [first physics upgrades](docs/adr/ADR-005-phase-a-physics-upgrades.md).

## Development

```bash
make install-all          # dev + api + onnx + viz extras
make test                 # full test suite
make test-cov             # HTML coverage report in htmlcov/
make lint                 # ruff check
make format               # ruff check --fix
make benchmark            # inference latency table
make sweep                # 9-combo hyperparameter sweep
make export               # ONNX export
```

The latest [CI run](https://github.com/eric-rolph/nv-maser-twin/actions/workflows/ci.yml) on `main` had 2,756 tests passed and 31 skipped. The skipped ones need CUDA or the optional MRzeroCore library.

| Extra | Packages | Needed for |
|---|---|---|
| `dev` | pytest, pytest-cov, ipykernel, jupyter, httpx, pre-commit | Tests and notebooks |
| `api` | fastapi, uvicorn[standard] | The HTTP server |
| `viz` | pyqtgraph, PyQt6 | The live `demo` window |
| `onnx` | onnxscript, onnxruntime | ONNX export and checking |

Optional commit checks: `pip install pre-commit`, then `pre-commit install`. For JSON logs, set `LOG_FORMAT=json` before `serve`.

## License

[MIT](LICENSE)
