# NV Maser "Tricorder" Digital Twin

`Python 3.10+` `PyTorch` `FastAPI` `Tests: 2757 passed`

Real-time digital twin of an active magnetic shimming system for a **Nitrogen-Vacancy (NV) center diamond maser** — simulates, trains, serves, and reinforcement-learns a shimming policy that keeps the B₀ field uniform to < 100 ppm.

The twin includes a full physics stack (NV spin dynamics, optical pump, thermal coupling, Halbach array, cavity QED, signal chain SNR) and a PPO-based RL pipeline with closed-loop validation.

> **Hardware companion**: The physical maser build lives in a separate repository → [`nv-maser-hardware`](https://github.com/eric-rolph/nv-maser-hardware).  
> This repo defines the **simulation & specs**; the hardware repo implements them in KiCad, CAD, and firmware.

---

## What it does

1. Simulates a base magnetic field from a permanent Halbach array (50 mT) with multipole harmonics
2. Introduces realistic spatial disturbances (harmonics, mains hum, transient spikes, DC drift, thermal noise)
3. Models NV spin dynamics, optical pumping, and maser gain/threshold physics
4. Couples thermal effects (pump heating → T₂* degradation, cavity Q reduction)
5. Computes end-to-end signal chain SNR budget (sensor noise, ADC quantization, DAC settling)
6. Runs a PyTorch neural controller (CNN / MLP / LSTM) to compute corrective coil currents
7. Evaluates with a closed-loop time-stepping simulator (disturbance → sensor → controller → DAC → coils → field)
8. Trains via supervised learning or PPO reinforcement learning with physics-informed loss
9. Exposes a FastAPI REST server so external hardware can query the controller over HTTP
10. Exports trained models to ONNX for hardware-accelerated or cross-runtime deployment
11. Tracks all training runs in a local SQLite experiment database

### Mental model (audio analogy)

| Audio analogy | Magnetic equivalent | Code role |
|---|---|---|
| Pure sine wave | Base field B₀ (Halbach array) | `FieldEnvironment.base_field` |
| Noise / modulation | External interference | `DisturbanceGenerator` |
| Auto-Tune plugin | Supervised shimming controller | `ShimController` (CNN/MLP/LSTM) |
| Inverted control signal | Corrective coil currents | Model output → coil superposition |
| Flat output waveform | Uniform net field | `FieldUniformityLoss` → 0 |
| Game environment | RL shimming environment | `ShimmingEnv` (gym-compatible) |
| Self-learning DJ | PPO policy gradient with GAE | `PPOTrainer` + `ActorCritic` |
| Feedback loop monitor | Closed-loop time-stepper | `ClosedLoopSimulator` |

---

## Architecture

> See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for Mermaid diagrams, data flow, and the full module map.

```
src/nv_maser/
├── config.py               Pydantic SimConfig — all tunable parameters
├── physics/
│   ├── grid.py             2D spatial grid (64×64, 10 mm span)
│   ├── base_field.py       Halbach B₀ generator (multipole harmonics)
│   ├── disturbance.py      Spatial harmonics + mains hum + transients + DC drift
│   ├── coils.py            Spatial gradient harmonic shim coil model
│   ├── environment.py      Unified physics environment compositor
│   ├── nv_spin.py          NV center spin dynamics (T₁/T₂/T₂* relaxation)
│   ├── optical_pump.py     Optical pumping & polarization transfer
│   ├── thermal.py          Thermal model (pump heating → T₂*/Q degradation)
│   ├── halbach.py          Halbach multipole field generator
│   ├── cavity.py           Cavity QED threshold, cooperativity, magnetic Q, Q-boost
│   ├── signal_chain.py     Signal chain SNR budget + noise temperature
│   ├── maxwell_bloch.py    5-variable Maxwell-Bloch ODE solver
│   ├── spectral.py         Frequency-resolved inversion profiles & hole burning
│   ├── dipolar.py          Spin-spin dipolar interaction & spectral diffusion
│   ├── spectral_maxwell_bloch.py  Frequency-resolved Maxwell-Bloch solver
│   ├── pulsed_pump.py      Pulsed optical pump ODE solver
│   ├── closed_loop.py      Time-stepping closed-loop shimming simulator
│   └── … ~40 more          Amplifier, quantum noise, superradiance, squeezing,
│                           gain lock, shielding, single-sided magnet, depth
│                           profiling, adapters (magpylib/sigpy/EPG/MRzero),
│                           phase validators — full map in docs/ARCHITECTURE.md
├── calibration/
│   └── field_map.py        FieldMap .npz container — measured maps replace the
│                           simulated B₀ via calibration.reference_map_path
├── model/
│   ├── controller.py       CNN / MLP / LSTM controllers + build_controller()
│   ├── training.py         Supervised training loop, checkpointing, tracker integration
│   └── loss.py             Physics-informed loss (field variance + gain budget + cooperativity)
├── api/
│   └── server.py           FastAPI server (/health, /shim, /metrics, /reload, /info, /ui)
├── rl/
│   ├── env.py              ShimmingEnv — gym-compatible RL environment
│   ├── ppo.py              PPO algorithm (ActorCritic, GAE, RolloutBuffer, PPOTrainer)
│   └── bridge.py           RL/supervised → closed-loop bridge (load + validate)
├── export/
│   └── onnx_export.py      ONNX export via torch.onnx.export
├── tracking/
│   └── tracker.py          SQLite experiment tracker (stdlib sqlite3)
├── data/
│   └── dataset.py          Content-addressed .npz dataset cache (SHA-256)
└── main.py                 CLI: train / demo / evaluate / dataset / export / serve / fieldmap

scripts/
├── train_rl.py             REINFORCE policy-gradient baseline
├── train_ppo.py            PPO training CLI (modern RL)
├── train_sensor_controller.py  16-Hall-sensor-aware CNN training + ONNX export
├── run_sweep.py            Hyperparameter grid search (lr × arch)
├── eval_baseline.py        LSQ vs NN vs PPO comparison (open + closed loop)
├── halbach_tolerance_study.py  Buildability: tolerances × segments × shimming
├── real_3d_shimming_study.py   3D magpylib/Biot-Savart, cavity EM & vector B1 perp B0 audit
├── breakthrough_validation_study.py  Tracks 1–4: Varactor+CPMG+Pre-Pol, Superradiant MB, 3D MoDL MRI, Direct NV
├── export_onnx.py          ONNX export CLI
├── build_dataset.py        Dataset pre-build CLI
└── show_experiments.py     Inspect SQLite experiment history

benchmarks/
└── benchmark_inference.py  Multi-arch latency benchmark (CNN, MLP, LSTM)

docs/adr/                   Architecture Decision Records (ADR-001 – ADR-034)
config/default.yaml         Default simulation parameters (YAML, deep-merge)
experiments/                SQLite runs.db — auto-created on first train
tests/                      2757 passed, 30 skipped (CUDA, MRzeroCore optional lib)
checkpoints/                Saved model weights + optional model.onnx (git-ignored)
```

---

## Quick start

```bash
# Install core + dev + API dependencies
pip install -e ".[dev,api]"

# Or use make
make install
```

### Training

```bash
# Supervised training — CNN by default
python -m nv_maser train
python -m nv_maser train --arch mlp --epochs 100 --samples 20000
python -m nv_maser train --arch lstm --config my_config.yaml

# Hyperparameter sweep across lr × arch (9 combos, 5 epochs each)
python scripts/run_sweep.py --epochs 5

# After training, view run history
python scripts/show_experiments.py
python scripts/show_experiments.py --run-id 1
```

### Inference server

```bash
pip install -e ".[api]"
python -m nv_maser serve                          # starts on 127.0.0.1:8000
python -m nv_maser serve --host 0.0.0.0 --port 9000

# OR with make
make serve
```

Open **http://localhost:8000/ui** for the live status dashboard.

### ONNX export

```bash
# Export after training
python -m nv_maser export
python -m nv_maser export --output checkpoints/model.onnx --arch cnn --opset 17

# OR
make export
```

### Dataset pre-build

```bash
python -m nv_maser dataset --num-samples 50000 --cache-dir dataset_cache/
```

### RL training

```bash
# REINFORCE baseline
python scripts/train_rl.py --episodes 500 --arch cnn --steps 50 --seed 42

# PPO (recommended)
python scripts/train_ppo.py --timesteps 50000 --arch cnn --seed 42
python scripts/train_ppo.py --timesteps 100000 --arch cnn --eval-episodes 20
```

### Closed-loop validation

```python
from nv_maser.rl.bridge import validate_policy_closed_loop

# Validate a trained PPO policy in the full closed-loop simulator
summary = validate_policy_closed_loop(
    "checkpoints/rl/best_ppo.pt",
    duration_us=100_000,
    policy_type="ppo",
)
print(summary)  # mean_variance, mean_gain_budget, masing_fraction, ...
```

### Tests and benchmarks

```bash
make test                               # 2757 passed, 30 skipped
make test-cov                           # HTML coverage report in htmlcov/
make lint                               # ruff check
make benchmark                          # multi-arch latency table
pytest tests/test_api.py -v             # API endpoint tests (23 tests)
pytest tests/test_integration.py -v     # End-to-end integration tests
```

---

## Performance

Measured on CPU (PyTorch 2.x, no CUDA), 300 reps per architecture after 20 warm-up passes.

| Architecture | Params | B=1 Median | B=1 P95 | Spec |
|---|---|---|---|---|
| CNN | 32,872 | 0.28 ms | 1.35 ms | ✅ PASS |
| MLP | 2,262,920 | 0.14 ms | 0.27 ms | ✅ PASS |
| LSTM | 881,640 | 0.46 ms | 1.62 ms | ✅ PASS |

**Spec**: B=1 median inference < 1.0 ms on CPU (PyTorch 2.x)

RL environment step latency: ~0.030 ms mean (100-step benchmark, `ShimmingEnv.step()`).

---

## Baselines and buildability

The coil field is **linear in the currents**, so ridge least-squares is the provably optimal open-loop correction — every learned controller is bounded by it. `scripts/eval_baseline.py` reports all controllers against that bound and against the absolute masing tolerance (field std ≤ 11.4 µT for the default design, from `max_tolerable_b_std`):

| Method (open loop, 500 samples) | Mean residual std | Improvement | Closed-loop (full / 16 Hall) | Reaches masing tolerance |
|---|---|---|---|---|
| No shimming | 4119 µT | 1.00× | 4749 / 4749 µT | 0% |
| **Least-squares (optimal bound)** | 3322 µT | **1.24×** | **4157 / 4142 µT** | 0% |
| CNN (supervised, `best.pt`) | 3352 µT | 1.23× | 4180 / 4547 µT | 0% |
| PPO (`best_ppo.pt`) | 3850 µT | 1.07× | 4615 / 4311 µT | 0% |

Two honest readings of this table:

1. **The CNN sits at the linear optimum** — it has learned the projection correctly, but a 30-line closed-form solver matches it at ~50× lower latency and holds up cleanly under 16-sensor RBF Hall feedback (`4142 µT` vs `4547 µT` for CNN). Incremental PPO (`4311 µT`) degrades more gracefully than the one-shot supervised CNN under sparse sensor interpolation mismatch.
2. **The default synthetic benchmark is unwinnable.** The 8-harmonic coil basis captures only ~⅓ of the band-limited disturbance energy, and the 4 mT disturbance scale is ~350× the masing tolerance. No controller of any kind reaches masing on this task — it measures basis projection quality, not maser viability.

The physically real shimming problem — static Halbach manufacturing error, which *is* dominated by low-order multipoles the coils can cancel — looks very different. `scripts/halbach_tolerance_study.py` (200 realizations per cell, one static least-squares shim, currents ≤ 1 A):

| Build quality (Br/angle/position tol.) | 8 segments | 16 segments | 24 segments |
|---|---|---|---|
| Precision (0.5% / 0.5° / 0.02 mm) | 1.5% mase | **62% mase** | **82% mase** |
| Standard (1% / 1° / 0.05 mm) | 0% | 5.5% | 15% |
| Budget (2% / 1° / 0.10 mm) | 0% | 2.5% | 5.5% |

**Design takeaway:** the default 8-segment array cannot be shimmed into masing range at any realistic tolerance; **16–24 grade-sorted segments plus a single static shim** is the minimum buildable configuration predicted by the twin.

### 3D `magpylib` & Biot-Savart Physical Validation

`scripts/real_3d_shimming_study.py` and `nv_maser.physics.halbach_3d` verify the full design in 3D without infinite-cylinder or abstract-polynomial idealizations:

- **Split-ring 50 mT Halbach**: An unsplit `R_in = 7 mm, R_out = 15 mm` N52 ring yields `243–1040 mT` in 3D (far off `50 mT`), and a single finite 30 mm ring has `214 µT` axial saddle curvature. Splitting two 16-segment `3×3×15 mm` N52 rings at `r_mid = 20.51 mm` (`38 mm` bore) across an `axial_gap = 5.04 mm` yields **`49.96 mT`** at **`3.63 µT` ideal std** (`32.4 g` magnet mass).
- **3D Biot-Savart shim coils (50 builds × 3 tiers)**: With 8 × 30-turn `10 mm` copper loops at `r = 15.5 mm` (`R = 0.32 Ω`, `L = 11.7 µH`, `0.354 mT/A`), precision tolerances (`0.5% / 0.5° / 0.02 mm`) hit **`98.0%` mase yield** (`6.80 µT` median std, `16 mW` typical coil power).
- **Coupled 200 ms closed-loop stress test**: Under `61.2 dB` mu-metal shielding, `50 µT` far-field lab interference, `2 µT` 50 Hz mains hum, smooth `200 µT` transient spikes, laser pump thermal drift, and **16 noisy Hall sensors (`100 nT`)**, closed-loop shimming maintains **`97.0%` masing** (`8.46 µT` mean std vs `17.89 µT` / `0%` unshimmed, `Q_m = 6107 < Q_L`, `C = 1.23`, `T_a = 206.6 K`, `SNR = 75.9 dB`).
- **Physical `1.47 GHz` dielectric TE₀₁δ cavity (`cavity_geometry.py`)**: With rigorous PEC-shielded $E_{\phi}(b)=0$ / $\sinh$ endcap BCs inside the `38 mm` Halbach bore, `TiO₂` ($\epsilon_r=85$) now requires `R_{\text{sh}}=16.5$ mm / `OD=35.0$ mm ($r=15.45$ mm, $h=16$ mm) delivering $f_0=1.459$ GHz, $V_m=1.96$ cm³, $Q_0=6,947$ / $Q_L=4,632$; `SrTiO₃` ($\epsilon_r=300$) fits `R_{\text{sh}}=15$ mm ($r=6.885$ mm, $h=10$ mm) at $f_0=1.479$ GHz, $V_m=0.32$ cm³, $Q_0=3,175$ / $Q_L=2,117$ ($R_{\text{th}}=3.1$ °C/W). Both miss threshold at `0.6 ppm` and mase at `3–10 ppm` NV⁻ ($C=3.58–17.33$); the legacy `R_{\text{sh}}=15$ mm `TiO₂` $r=14.5$ mm hits $1.548$ GHz, proving the earlier $11{,}281$/$1.48$ cm³ numbers were artifacts of zero endcap loss.
- **Vector $\vec{B}_1 \perp \vec{B}_0$ reciprocity (`surface_coil.py`, `single_sided_magnet.py`)**: Coaxial `Barrel (B₀∥z) + Spiral (B₁∥z)` produces a `0.00 µT/A` on-axis dead zone; pairing the `947 g` transverse **Marble 3-block magnet (`B₀ ∥ x = 45.1 mT @ 15 mm`) + Spiral (`B₁ ∥ z`)** restores **`74.05 µT/A`** orthogonal coupling (`SNR_10mm = 3.55` at `200 K / 2 mm` slice).
- **Breakthrough Tracks 1–4 (`scripts/breakthrough_validation_study.py`, [ADR-034](docs/adr/ADR-034-breakthrough-quantum-matched-mri-and-superradiant-twin.md))**:
  1. **Quantum-Matched Parametric Inductive Stack (`up_conversion.py`, `snr_calculator.py`)**: Replaces the `-6.5 dB` (`1,862 K`) passive DBM penalty with a Manley-Rowe varactor up-converter (`+28.3 dB` gain, `19 K`), 64-echo CPMG matched filter, `77 K` Cu-RRR6 / YBCO HTS coil, and `0.35 T` pre-polarization — raising `15 mm` muscle SNR (`3 mm`, `256` avg) from **`0.54 → 7.80`** (`300 K` varactor + CPMG) → **`30.78`** (`+0.35 T` pre-pol at `300 K`) → **`429.9`** (`77 K` HTS + `0.35 T`).
  2. **Unified Collective Maxwell-Bloch (`maxwell_bloch.py`, `spectral_maxwell_bloch.py`, `squeezing_dynamics.py`)**: Fixes $N_{\text{eff}}$ collective normalization (`4.25e10` CW photons matching analytical energy balance to `1e-6`, `6.55 µW` dipolar-refilled bursts), models `100 W` pulsed pumping, and quantifies passive OAT (`0 dB`) vs driven cavity QND squeezing (`20.8–28.4 dB` with $T_2$ decoupling).
  3. **Full-Physics 3D MRI Forward & Unrolled MoDL Recon (`mri_forward_3d.py`, `mri_recon_3d.py`)**: Simulates Marble $B_0(\mathbf{r})$ off-resonance (`371.5 kHz` ptp), vector $B_{1,\perp}(\mathbf{r})$, and Maxwell-compensated `Gx`/`Gy` nonlinear gradients; model-based FISTA-TV (`20.17 dB`) and deep unrolled MoDL (`20.55 dB`, `2.1×` higher hemorrhage CNR) invert distortion over naive FFT (`13.74 dB`).
  4. **Coil-Free Direct NV-Maser Readout (`direct_nv_readout.py`)**: With a `2 µm` Ag / slotted low-eddy shield (`20.9 fT/√Hz` vs `467 fT/√Hz` solid Cu) and Finemet concentrator, direct NV readout hits `1.4–2.1 fT/√Hz`, crossing `300 K` coils below `448 kHz` (baseband FM) and `2.13 MHz` (Floquet dressed).
- **Sensor-aware CNN (`scripts/train_sensor_controller.py`)**: Training on 16-sensor RBF reconstructions lowers 16-Hall closed-loop error from `4547 µT → 4166 µT` (within `0.6%` of the `4142 µT` linear optimum), exported to `checkpoints/model.onnx`.

---

## API reference

### `GET /health`

```json
{
  "status": "ok",
  "model_loaded": true,
  "grid_size": 64,
  "arch": "cnn",
  "coils": 8,
  "uptime_s": 42.1
}
```

### `GET /info`

Static model/server info — no side-effects.

```json
{
  "version": "1.0.0",
  "arch": "cnn",
  "grid_size": 64,
  "num_coils": 8,
  "onnx_available": false
}
```

### `POST /shim`

**Request body**

```json
{
  "distorted_field": [[...64 rows, each 64 floats (Tesla)...]]
}
```

**Response** (`ShimResponse`)

| Field | Type | Description |
|---|---|---|
| `currents` | `float[8]` | Corrective coil currents in Amps |
| `corrected_field_variance` | `float` | Residual field variance after correction |
| `distorted_field_variance` | `float` | Input field variance before correction |
| `improvement_factor` | `float` | Variance ratio (before/after) |
| `inference_ms` | `float` | Model forward-pass wall time |

Returns `503` if no checkpoint is loaded, `422` if field is not 64×64 or contains NaN/Inf.

### `POST /reload`

Hot-reloads `checkpoints/best.pt` without restarting the server. Returns `404` if no checkpoint exists.

### `GET /metrics`

Prometheus plain-text exposition format:

```
nv_maser_shim_requests_total 100
nv_maser_shim_errors_total 2
nv_maser_shim_latency_ms_avg 0.3100
nv_maser_arch{arch="cnn"} 1
nv_maser_coils 8
```

### `GET /ui`

Browser-based status dashboard — auto-refreshes every 5 seconds using `fetch` against `/health` and `/metrics`. No dependencies, works fully offline.

---

## Experiment tracking

Every `python -m nv_maser train` run is automatically logged to `experiments/runs.db` (created on first use, stdlib `sqlite3`). Use the CLI to inspect:

```bash
python scripts/show_experiments.py                # table of all runs
python scripts/show_experiments.py --run-id 3     # epoch-by-epoch metrics for run 3
```

Programmatic access:

```python
from nv_maser.tracking import ExperimentTracker

tracker = ExperimentTracker()
for run in tracker.list_runs():
    print(run["arch"], run["best_val_loss"])
```

---

## Configuration

All simulation parameters live in `SimConfig` (Pydantic v2). Defaults load from `config/default.yaml`. Override any sub-tree with your own YAML — deep-merge is applied, so only changed keys are needed:

```bash
python -m nv_maser train --config my_config.yaml
python scripts/train_rl.py --config my_config.yaml
```

Example override:

```yaml
model:
  architecture: lstm
training:
  epochs: 100
  learning_rate: 5e-4
  auto_export_onnx: true        # export ONNX automatically after training
coils:
  num_coils: 16
```

---

### Measured field maps (hardware in the loop)

The twin can train and evaluate against a **measured** B₀ map instead of the simulated one — this is how data from [`nv-maser-hardware`](https://github.com/eric-rolph/nv-maser-hardware) closes the simulation↔reality gap.

```bash
# 1. Export the simulation reference map (hardware commissioning baseline)
python -m nv_maser fieldmap --output calibration/reference_map.npz

# 2. Hardware team measures the real magnet and saves a FieldMap .npz
#    (same schema — see nv-maser-hardware/calibration/FORMAT.md)

# 3. Point the twin at the measured map
python -m nv_maser train --config my_config.yaml
```

```yaml
# my_config.yaml
calibration:
  reference_map_path: path/to/measured_map.npz
```

The map is validated (nominal B₀ must be within 5% of `field.b0_tesla`) and regridded onto the simulation grid if its axes differ. Everything downstream — training data, closed-loop simulation, RL — then runs on the measured field. Compare maps programmatically with `nv_maser.calibration.compare_maps`.

---

## Architecture Decision Records

34 ADRs live in [docs/adr/](docs/adr/) covering controller design, API hardening, RL environment, physics models (quantum noise, superradiance, Q-boost, shielding, 3D magnetostatics, dielectric cavity EM, vector reciprocity, varactor parametric readout, 3D unrolled MRI recon, …), and milestone validators. Foundational ones:

| ADR | Title | Decision |
|---|---|---|
| [ADR-001](docs/adr/ADR-001-controller-architecture.md) | Controller Architecture — CNN vs MLP | CNN is default; MLP/LSTM via `--arch` |
| [ADR-002](docs/adr/ADR-002-api-design.md) | FastAPI REST Inference Server | FastAPI + uvicorn; hardened with CORS, body guard, security headers |
| [ADR-003](docs/adr/ADR-003-rl-environment-design.md) | RL Environment Design | Standalone `ShimmingEnv`, no gymnasium dependency |
| [ADR-004](docs/adr/ADR-004-temporal-controller-lstm.md) | Temporal Controller — LSTM | CNN extractor → 2-layer LSTM → linear head |
| [ADR-005](docs/adr/ADR-005-phase-a-physics-upgrades.md) | Phase A Physics Upgrades | Magnetic Q, noise temp, orientation, spectral overlap |

---

## Development

```bash
# Install everything
make install-all          # dev + api + onnx + viz extras

# Common tasks
make test                 # pytest -q
make test-cov             # pytest + HTML coverage
make lint                 # ruff check
make format               # ruff --fix
make benchmark            # inference latency table
make sweep                # 9-combo hyperparameter sweep
make export               # ONNX export

# Pre-commit hooks (optional)
pip install pre-commit
pre-commit install
```

### Optional dependencies

| Extra | Packages | Required for |
|---|---|---|
| `dev` | pytest, pytest-cov, httpx, jupyter, pre-commit | Testing and notebooks |
| `api` | fastapi, uvicorn[standard] | REST inference server |
| `viz` | pyqtgraph, PyQt6 | Real-time `demo` dashboard |
| `onnx` | onnxscript, onnxruntime | ONNX export + runtime verification |

### Structured logging

Set `LOG_FORMAT=json` to emit newline-delimited JSON log records (useful with log aggregators):

```bash
LOG_FORMAT=json python -m nv_maser serve
```

---

## Physics modules

The digital twin includes a multi-physics simulation stack built across Phases 1–9+:

| Phase | Module | Key outputs |
|---|---|---|
| 1 | **NV Spin Dynamics** | T₁, T₂, T₂* relaxation; polarization; masing threshold |
| 2 | **Closed-Loop Hardware** | Sensor noise, ADC quantization, DAC settling, coil dynamics |
| 3 | **Thermal Coupling** | Pump heating → T₂*/Q degradation, effective temperature |
| 4 | **Halbach Multipole** | Realistic B₀ field with higher-order harmonics |
| 5 | **Signal Chain SNR** | End-to-end SNR budget from sensor to corrected field |
| 6 | **Cavity QED** | Cooperativity, masing threshold, gain budget |
| 7 | **Physics-Informed ML** | Loss terms for gain budget + cooperativity; RL reward shaping |
| 8 | **PPO RL + Disturbances** | PPO with GAE; mains hum, transient spikes, DC drift |
| A | **Analytical Quick Wins** | Magnetic Q_m, noise temperature, orientation correction, spectral overlap (ADR-005) |
| B | **Collective Maxwell-Bloch** | **Unified N_eff-normalised** 5-variable mean-field ODE, steady-state power matching amplifier.py to 1e-6 (ADR-034) |
| C | **Spectral & Dipolar Physics** | q-Gaussian lineshape, hole burning, dipolar T₁ refill (Kersten 2026), spectral diffusion |
| D | **Practical Enhancements** | Depth-resolved optical pump, `100 W` pulsed pump (Long 2025), Q-boost cavity gain (Wang 2024) |
| E | **Varactor Parametric Stack** | Manley-Rowe `MA46H200` up-converter (`+28.3 dB`), `64`-echo CPMG matched filter, `77 K` Cu-RRR6 / YBCO HTS cold finger, `0.35 T` pre-polarization (SNR `0.54 → 429.9` at 15 mm) |
| F | **3D MRI Forward + Recon** | 3D `magpylib` Marble $B_0(\mathbf{r})$, vector $B_{1,\perp}(\mathbf{r})$, compensated planar Golay gradients, FISTA-TV & GPU Unrolled MoDL (20.5 dB PSNR) |
| G | **Direct NV Readout & Crossover** | `2 µm` Ag slotted low-eddy shield, Finemet flux concentration, baseband FM & Floquet dressed sensitivity (`1.4–2.1 fT/√Hz`, crossover `448 kHz – 2.13 MHz`) |

All physics models feed into `FieldEnvironment.compute_uniformity_metric()` which returns a unified metrics dict (SNR, cooperativity, gain budget, thermal load, pump saturation, Maxwell-Bloch dynamics, spectral profiles, dipolar coupling).

---

## Physics Regression Testing

The simulation is validated against published experimental values from the four source papers — not just internal self-consistency. `tests/test_physics_regression.py` contains 27 tests across 6 classes:

| Test Class | Paper | Validated Quantity |
|---|---|---|
| `TestWang2024QBoost` | Wang et al. 2024 | Q₀ = 11,000 → Q_eff = 650,000 via electronic feedback |
| `TestWang2024NoiseTemperature` | Wang et al. 2024, Eq. 4 | Amplifier noise at analytic limit points |
| `TestBeerLambertAbsorption` | General | P_abs = P·(1−e^{−αd}) at constructed optical depths |
| `TestKersten2026DipolarRefilling` | Kersten et al. 2026 | α = 0.5 stretched-exponential (dipolar) vs α = 1 (exponential) |
| `TestNVTransitionFrequency` | Long et al. 2025 | ν− = D − γₑB₀ matches default cavity at 50 mT |
| `TestCooperativityScaling` | All | C ∝ Q, C ∝ T₂\*, gain-budget scaling |
| `TestKersten2026BurstDynamics` | Kersten et al. 2026 | Spectral hole burning + dipolar-refilled `~µW` sustained masing |

`tests/test_maxwell_bloch.py`, `tests/test_spectral_maxwell_bloch.py`, `tests/test_direct_nv_readout.py`, and `tests/test_mri_3d.py` additionally verify:
- **Collective MB normalization**: `compute_steady_state_power()` matches ODE steady-state to `1e-6` (`4.25e10` photons / `-47.7 dBm`), and monochromatic limit spectral ↔ scalar photon ratio to within `30 %`.
- **Manley-Rowe varactor forward chain**: `> +25 dB` net USB gain, `< 30 K` noise temp, `T_sys < 110 K` at `77 K`.
- **CPMG + pre-pol + cryo SNR stack**: `0.54 → 7.80` (`300 K`) → `429.9` (`77 K` HTS + `0.35 T`) at `15 mm` muscle, `3 mm` voxel.
- **Shield eddy Nyquist crossover**: thin-film `2 µm` Ag `~20 fT/√Hz` vs thick `1 mm` Cu `~467 fT/√Hz`; direct NV beats `300 K` coil below `448 kHz` (FM) / `2.13 MHz` (Floquet).
- **3D MRI recon (24 mm FOV)**: Marble `371.5 kHz` ptp off-resonance; 77 K stack `20.17 dB` FISTA-TV / `20.55 dB` MoDL vs `13.74 dB` FFT.

> **Note on physics penalties**: When `loss_type = "physics"`, `Trainer._forward_step` computes gain-budget and cooperativity penalties via NumPy and adds them as non-differentiable scalar offsets to the field-uniformity loss. No gradients flow through the physics terms — they act as adaptive loss weighting per batch.

---

## License

MIT
