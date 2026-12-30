# Architecture

> [!WARNING]
> **This guide is superseded (note of 2026-12-29).** It describes the retired 50 mT, 1.47 GHz concept with the maser inside the probe, and the numbers below belong to that concept. The design basis, [DESIGN_BASIS.md](design-basis/DESIGN_BASIS.md), replaces it (decision record: [ADR-035](adr/ADR-035-design-basis-rebaseline.md)). In the basis the imaging instrument is a single-sided NMR probe with a conventional receiver, and the maser is not in the imaging path: it is a separate research module at 452.10 mT and 9.800 GHz that cannot improve the imaging signal-to-noise ratio. At 50 mT the optically pumped level is the lower level of the 1.47 GHz line, so the maser described below would absorb, not amplify. Nothing has been built or measured; the numbers of the basis are also model and literature values.
> Since that date `FieldEnvironment.compute_uniformity_metric()` returns field statistics and the old masing metric only. The SNR, thermal load, pump saturation, Maxwell-Bloch, spectral and dipolar results that this guide names are no longer in its report, and the reinforcement-learning environment `ProbeShimmingEnv` is removed (see `changelog.d/twin-legacy-cut.md`).

> NV Maser "Tricorder" Digital Twin — system architecture overview.

## System Diagram

```mermaid
graph TB
    subgraph Config["Configuration Layer"]
        SC[SimConfig<br/>24 Pydantic models]
    end

    subgraph Physics["Physics Engine (63 modules)"]
        direction TB
        Grid[SpatialGrid<br/>64×64, 10 mm]
        BF[BaseField<br/>Halbach B₀]
        Dist[Disturbance<br/>harmonics, mains, drift]
        Coils[ShimCoilArray<br/>gradient harmonics]
        ENV[FieldEnvironment<br/>compositor]
        NV[NV Spin<br/>T₁/T₂/T₂*]
        Pump[Optical Pump<br/>polarization]
        Thermal[Thermal Model<br/>heating → Q/T₂* shift]
        Cavity[Cavity QED<br/>cooperativity, threshold]
        SC_mod[Signal Chain<br/>SNR budget]
        MB[Maxwell-Bloch<br/>ODE solver]
        CL[Closed Loop<br/>time-stepping sim]

        Grid --> ENV
        BF --> ENV
        Dist --> ENV
        Coils --> ENV
        NV --> ENV
        Pump --> ENV
        Thermal --> ENV
        Cavity --> ENV
        SC_mod --> ENV
        MB --> ENV
        ENV --> CL
    end

    subgraph ML["ML Layer"]
        direction TB
        Ctrl[Neural Controller<br/>CNN / MLP / LSTM]
        Loss[Physics Loss<br/>variance + gain + coop]
        Trainer[Supervised Trainer<br/>checkpointing, tracker]
        PPO[PPO Trainer<br/>ActorCritic, GAE]
        ShimEnv[ShimmingEnv<br/>gym-style RL env]
        Bridge[Bridge<br/>policy → closed-loop]

        Ctrl --> Trainer
        Loss --> Trainer
        Ctrl --> PPO
        ShimEnv --> PPO
        Bridge --> CL
    end

    subgraph Serving["Serving Layer"]
        API[FastAPI Server<br/>6 endpoints]
        ONNX[ONNX Export]
    end

    subgraph Infra["Infrastructure"]
        DB[SQLite Tracker<br/>experiment history]
        Docker[Docker<br/>multi-stage, non-root]
    end

    SC --> Physics
    SC --> ML
    Physics --> ML
    Ctrl --> API
    ENV --> API
    Ctrl --> ONNX
    Trainer --> DB
    PPO --> DB
    API --> Docker
```

## Layer Dependencies

```
config.py (SimConfig — 24 Pydantic models)
    │
    ├── physics/  ← config only
    │   ├── grid.py, base_field.py, disturbance.py, coils.py
    │   ├── nv_spin.py, optical_pump.py, thermal.py
    │   ├── cavity.py, signal_chain.py, maxwell_bloch.py
    │   ├── environment.py  ← composes all physics
    │   └── closed_loop.py  ← time-stepping simulator
    │
    ├── model/  ← config + physics
    │   ├── controller.py  (CNN / MLP / LSTM factory)
    │   ├── loss.py         (physics-informed: variance + gain_budget + cooperativity)
    │   └── training.py     (supervised loop + checkpointing)
    │
    ├── rl/  ← config + physics + model
    │   ├── env.py    (ShimmingEnv — gym-style wrapper over FieldEnvironment, no gymnasium dependency)
    │   ├── ppo.py    (ActorCritic, GAE, RolloutBuffer, PPOTrainer)
    │   └── bridge.py (load trained policy → closed-loop validation)
    │
    └── api/  ← config + physics + model
        └── server.py  (FastAPI — /health /shim /metrics /reload /info /ui)
```

## Source Tree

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
│                           phase validators — see "Physics Module Map" below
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
│   ├── env.py              ShimmingEnv — gym-style RL environment, no gymnasium dependency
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
├── real_3d_shimming_study.py   3D magpylib/Biot-Savart, cavity EM & vector B1 perp B0 audit (removed)
├── breakthrough_validation_study.py  Tracks 1–4: Varactor+CPMG+Pre-Pol, Superradiant MB, 3D MoDL MRI, Direct NV (removed)
├── export_onnx.py          ONNX export CLI
├── build_dataset.py        Dataset pre-build CLI
└── show_experiments.py     Inspect SQLite experiment history

benchmarks/
└── benchmark_inference.py  Multi-arch latency benchmark (CNN, MLP, LSTM)

docs/adr/                   Architecture Decision Records (ADR-001 – ADR-034)
config/default.yaml         Lists the default parameters (YAML)
experiments/                SQLite runs.db — training history
tests/                      Test suite (one test needs CUDA)
checkpoints/                Saved model weights + optional model.onnx (git-ignored)
```

## Data Flow

### Supervised Training Path

```mermaid
sequenceDiagram
    participant C as Config
    participant E as FieldEnvironment
    participant T as Trainer
    participant M as Controller
    participant DB as SQLite Tracker

    C->>E: SimConfig
    E->>E: generate_training_data(N)
    E->>T: distorted_fields, disturbances
    T->>M: forward(field) → currents
    T->>E: apply_correction(currents)
    E->>T: corrected_field
    T->>T: physics_loss(corrected)
    T->>M: backward + step
    T->>DB: log(epoch, loss, metrics)
```

### RL Training Path

```mermaid
sequenceDiagram
    participant C as Config
    participant SE as ShimmingEnv
    participant E as FieldEnvironment
    participant PPO as PPOTrainer
    participant AC as ActorCritic

    C->>SE: SimConfig
    SE->>E: reset() → distorted field
    loop Episode steps
        SE->>AC: obs → action
        AC->>SE: coil currents
        SE->>E: apply_correction
        E->>SE: corrected field + reward
        SE->>PPO: store transition
    end
    PPO->>AC: update policy (GAE + clipped objective)
```

### Inference / Serving Path

```mermaid
sequenceDiagram
    participant HW as Hardware / Client
    participant API as FastAPI
    participant M as Controller
    participant E as FieldEnvironment

    HW->>API: POST /shim {field_map}
    API->>M: forward(field) → currents
    API->>E: apply_correction(currents)
    E->>API: corrected_field + metrics
    API->>HW: {currents, variance, snr, cooperativity}
```

## Physics Module Map

> The imaging modules named in this map and in the tree above (`planar_gradient`, `depth_profile`,
> `artifact_characterizer`, `snr_calculator`, `surface_coil`, the five adapters and the validators
> of phases 4, 6 and 9, with the single-sided magnet and depth profiling) were removed in wave 2 of
> the rebuild. Their successor is the package `nv_maser.imaging`; see `changelog.d/twin-imaging-core.md`.

| Domain | Modules | Key Outputs |
|--------|---------|-------------|
| **Field Generation** | `base_field`, `halbach`, `planar_gradient`, `depth_profile` | B₀ map (T) |
| **Disturbance** | `disturbance`, `thermal`, `quantum_noise`, `artifact_characterizer` | ΔB perturbations |
| **NV Dynamics** | `nv_spin`, `optical_pump`, `pulsed_pump` | T₂*, pump efficiency |
| **Cavity & Maser** | `cavity`, `maser_gain`, `q_boost`, `gain_lock` | Q, cooperativity, gain budget |
| **Signal Chain** | `signal_chain`, `snr_calculator`, `sensitivity` | SNR (dB), noise temperature |
| **Time-Domain** | `maxwell_bloch`, `spectral_maxwell_bloch` | Output power, photon number |
| **Spectral** | `spectral`, `dipolar`, `spin_squeezing`, `superradiance` | Inversion profiles, coupling |
| **Shimming** | `grid`, `coils`, `surface_coil`, `feedback`, `closed_loop` | Corrected field, loop metrics |
| **Adapters** | `magpylib_adapter`, `sigpy_adapter`, `epg_adapter`, `mrzero_adapter`, `susceptibility_adapter` | External library bridges |
| **Validation** | `phase1_validator`, `phase4_validator`, `phase6_validator`, `phase9_validator` | Pass/fail + diagnostic dicts |

### How the physics grew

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
| B | **Collective Maxwell-Bloch** | **Unified N_eff-normalised** 5-variable mean-field ODE, steady state matches the analytical power formula (ADR-034) |
| C | **Spectral & Dipolar Physics** | q-Gaussian lineshape, hole burning, dipolar T₁ refill (Kersten 2026), spectral diffusion |
| D | **Practical Enhancements** | Depth-resolved optical pump, `100 W` pulsed pump (Long 2025), Q-boost cavity gain (Wang 2024) |
| E | **Varactor Parametric Stack** | Manley-Rowe `MA46H200` up-converter (`+28.3 dB`), `64`-echo CPMG matched filter, `77 K` Cu-RRR6 / YBCO HTS cold finger, `0.35 T` pre-polarization (SNR `0.54 → 429.9` at 15 mm) |
| F | **3D MRI Forward + Recon** | 3D `magpylib` Marble B₀ field, vector B₁⊥ field, compensated planar Golay gradients, FISTA-TV & GPU Unrolled MoDL (20.55 dB PSNR) |
| G | **Direct NV Readout & Crossover** | `2 µm` Ag slotted low-eddy shield, Finemet flux concentration, baseband FM & Floquet dressed sensitivity (`1.4–2.1 fT/√Hz`, crossover `448 kHz – 2.13 MHz`) |

The letters and numbers are software phases. They are not the build phases in the hardware repo. Results for each are in [RESULTS.md](RESULTS.md).

All of these feed `FieldEnvironment.compute_uniformity_metric()`, which returns one report: SNR, cooperativity, gain budget, thermal load, pump saturation, Maxwell-Bloch dynamics, spectral profiles and dipolar coupling.

## Configuration Tree

`SimConfig` composes 24 Pydantic sub-models:

```
SimConfig
├── grid: GridConfig              # 64×64, 10 mm, 0.6 active fraction
├── field: FieldConfig            # B₀ = 50 mT, optional gradient
├── halbach: HalbachConfig        # Halbach geometry & tolerances
├── disturbance: DisturbanceConfig # Harmonics, mains, transients, drift
├── coils: CoilConfig             # Shim coil count & max current
├── nv: NVConfig                  # NV density, T₁/T₂/T₂*, pump efficiency
├── maser: MaserConfig            # Cavity Q, frequency, min gain budget
├── cavity: CavityConfig          # Mode volume, mirror reflectivity
├── optical_pump: OpticalPumpConfig # Power, wavelength, pulsed mode
├── signal_chain: SignalChainConfig # ADC/DAC bits, noise, temperature
├── model: ModelConfig            # Architecture, hidden size, layers
├── training: TrainingConfig      # LR, epochs, reward shaping
├── feedback: FeedbackConfig      # Hall sensor count, DAC bits
├── thermal: ThermalConfig        # Initial temp, cooling coefficient
├── viz: VizConfig                # Plot options
├── maxwell_bloch: MaxwellBlochConfig # Enable, duration, tolerances
├── spectral: SpectralConfig      # Enable, linewidth, detuning grid
├── dipolar: DipolarConfig        # Enable, NV density
├── single_sided_magnet: SingleSidedMagnetConfig
├── surface_coil: SurfaceCoilConfig
├── susceptibility: SusceptibilityConfig
└── depth_profile: DepthProfileConfig
```

## API Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/health` | Uptime, grid size, coil count, architecture |
| `POST` | `/shim` | Primary inference: field map → coil currents + physics metrics |
| `GET` | `/metrics` | Prometheus-compatible counters & latency |
| `GET` | `/info` | Model metadata & capability summary |
| `POST` | `/reload` | Hot-reload the model checkpoint |
| `GET` | `/ui` | Interactive web dashboard |

Authentication: optional `X-API-Key` header (set via `NV_MASER_API_KEY` env var). It protects `/shim` and `/reload`; the other endpoints are always open. With no key set, nothing is protected.

> **Untrained network:** if `checkpoints/best.pt` is missing, the server still starts, with random weights. `/shim` then returns meaningless currents and `/health` still says `model_loaded: true`. The startup log line says `checkpoint=random-init`. Never drive real coils from an unverified server.

The server always builds the default network, a CNN on a 64×64 grid with 8 coils. It ignores `--config` and `--arch`, so it cannot load a checkpoint trained with another network or coil count.

### `POST /shim`

Request body:

```text
{
  "distorted_field": [[...64 rows, each 64 floats (Tesla)...]]
}
```

Response:

| What it is | Field | Type |
|---|---|---|
| Corrective coil currents in amps | `currents` | `float[8]` |
| Field variance after correction | `corrected_field_variance` | `float` |
| Field variance before correction | `distorted_field_variance` | `float` |
| Variance ratio, before / after | `improvement_factor` | `float` |
| Time in the network | `inference_ms` | `float` |
| Simulated signal-to-noise ratio in dB | `snr_db` | `float` or null |
| Simulated cooperativity | `cooperativity` | `float` or null |
| Simulated gain budget | `gain_budget` | `float` or null |
| Whether cooperativity is above 1 | `masing` | `bool` or null |

| Problem | Status |
|---|---|
| Field is not 64×64, or contains NaN or Inf | `422` |
| Wrong or missing API key, when one is set | `401` |
| Request larger than 1 MB | `413` |
| More than 300 requests a minute (change with `NV_MASER_RATE_LIMIT_RPM`) | `429` |
| Server not initialised | `503` |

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

```json
{
  "version": "1.0.0",
  "arch": "cnn",
  "grid_size": 64,
  "num_coils": 8,
  "onnx_available": false
}
```

`version` is the version of the API, not of the package.

### `POST /reload`

Loads `checkpoints/best.pt` again without a restart. Returns `404` if the file does not exist.

### `GET /metrics`

Prometheus plain text:

```
nv_maser_shim_requests_total 100
nv_maser_shim_errors_total 2
nv_maser_shim_latency_ms_avg 0.3100
nv_maser_arch{arch="cnn"} 1
nv_maser_coils 8
```

### `GET /ui`

A status page that refreshes every 5 seconds from `/health` and `/metrics`. It needs no internet connection.

## Reading Past Runs from Python

```python
from nv_maser.tracking import ExperimentTracker

tracker = ExperimentTracker()
for run in tracker.list_runs():
    print(run["arch"], run["best_val_loss"])
```

## Key Design Decisions

See `docs/adr/` for formal Architecture Decision Records.

| Decision | Rationale |
|----------|-----------|
| **Pydantic config** | Single source of truth; JSON-serializable; validation built-in |
| **Frozen dataclasses** for physics results | Immutable, typed, IDE-friendly; `MaserMetrics`, `UniformityReport` |
| **`FieldEnvironment` compositor** | Isolates physics from ML; single call produces all metrics |
| **Gym-style RL env** | Familiar reset/step interface with no gymnasium dependency (ADR-003) |
| **SQLite experiment tracker** | Zero-dependency; local-first; no cloud lock-in |
| **Multi-stage Docker** | Minimal runtime image; non-root; read-only filesystem |
| **ONNX export** | Cross-runtime deployment (C++, WASM, edge devices) |
