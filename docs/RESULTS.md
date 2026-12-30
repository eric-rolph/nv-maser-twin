# Simulation results

> [!WARNING]
> **This page is superseded (note of 2026-12-29).** It describes the retired 50 mT, 1.47 GHz concept with the maser inside the probe, and the numbers below belong to that concept. The design basis, [DESIGN_BASIS.md](design-basis/DESIGN_BASIS.md), replaces it (decision record: [ADR-035](adr/ADR-035-design-basis-rebaseline.md)). In the basis the imaging instrument is a single-sided NMR probe with a conventional receiver, and the maser is not in the imaging path: it is a separate research module at 452.10 mT and 9.800 GHz that cannot improve the imaging signal-to-noise ratio. At 50 mT the optically pumped level is the lower level of the 1.47 GHz line, so the maser described below would absorb, not amplify. Nothing has been built or measured; the numbers of the basis are also model and literature values.

Every number on this page comes from a model. None is a measurement.

Unless a section says otherwise, the figures match what the current scripts print, checked on 22 December 2026. The section [Figures that changed](#figures-that-changed) lists older values that you may still find in decision records, the changelog and the hardware repo.

| Question | Section |
|---|---|
| How even must the field be? | [The masing limit](#the-masing-limit) |
| Which controller is best? | [Controllers compared](#controllers-compared) |
| How good must the magnet be? | [Magnet build quality, 2D](#magnet-build-quality-2d) and [3D](#magnet-build-quality-3d) |
| Does it hold up over time? | [Closed-loop stress test](#closed-loop-stress-test) |
| Does the cavity work? | [Microwave cavity](#microwave-cavity) |
| Could the probe see anything? | [Imaging magnet and coil](#imaging-magnet-and-coil) and [Signal and imaging studies](#signal-and-imaging-studies) |
| What is checked against published papers? | [Physics regression tests](#physics-regression-tests) |
| How fast is the controller? | [Controller speed](#controller-speed) |

## The masing limit

For the default design, the maser needs a field standard deviation of 11.36 µT or less over the active zone. That is 227 ppm of 50 mT. The value comes from `max_tolerable_b_std`. "Yield" below means the share of simulated builds inside this limit.

## Controllers compared

The coil field is linear in the currents, so least squares is the best possible one-shot correction. A learned controller can match it but not beat it. `scripts/eval_baseline.py` compares them on 500 samples of the default disturbances:

| Method | Error left | Improvement | Closed loop, full field / 16 Hall sensors | Reaches masing |
|---|---|---|---|---|
| No shimming | 4119 µT | 1.00× | 4749 / 4749 µT | 0% |
| **Least squares (best possible)** | 3322 µT | **1.24×** | **4157 / 4142 µT** | 0% |
| CNN, supervised (`best.pt`) | 3352 µT | 1.23× | 4180 / 4547 µT | 0% |
| PPO (`best_ppo.pt`) | 3850 µT | 1.07× | 4615 / 4311 µT | 0% |

The CNN and PPO rows are recorded results. Their trained models are not in the repo, so they could not be rerun. A rerun of the other two rows gave the same closed-loop values, and open-loop values of 4143 µT and 3314 µT (1.25×).

What this shows:

1. **The CNN is at the linear optimum.** A 30-line solver matches it at about 50× lower latency, and copes better with 16 sensors (4142 µT against 4547 µT). PPO, which corrects in steps, loses less than the CNN when sensors are sparse.
2. **The default task cannot be won.** The eight coils capture only about a third of the disturbance energy (a recorded result), and the 4 mT disturbance is about 350 times the masing limit. The task measures how well a controller uses the coils, not whether a maser would work.
3. **Training on sensor data helps.** `scripts/train_sensor_controller.py` trains on fields rebuilt from 16 Hall sensors. It lowered the CNN's 16-sensor error from 4547 µT to 4166 µT, within 0.6% of least squares. This is also a recorded result. The script saves `checkpoints/model.onnx`.

## Magnet build quality, 2D

A real magnet's errors are mostly smooth patterns that the coils can cancel, so this problem is very different from the training task above. `scripts/halbach_tolerance_study.py` builds 200 random magnets per cell and applies one fixed shim, with currents up to 1 A:

| Build quality | Strength / angle / position | 8 segments | 16 segments | 24 segments |
|---|---|---|---|---|
| Precision | 0.5% / 0.5° / 0.02 mm | 93% | **100%** | **100%** |
| Standard | 1% / 1° / 0.05 mm | 48.5% | 99% | 100% |
| Budget | 2% / 1° / 0.10 mm | 29.5% | 89% | 96.5% |
| Hand assembly | 5% / 2° / 0.30 mm | 3% | 23.5% | 37.5% |

More segments give more margin. This model treats the magnet as infinitely long, with the default 7 mm inner radius, so use it to compare segment counts. The 3D study below is the one to design from, and its yields are lower.

```bash
python scripts/halbach_tolerance_study.py --segments 16
```

## Magnet build quality, 3D

`nv_maser.physics.halbach_3d` uses `magpylib` for the magnets and the Biot–Savart law for the coils. It replaces the infinitely long magnet and the idealised coil shapes.

**Why the magnet is a split ring.** An unsplit N52 ring with a 7 mm inner and 15 mm outer radius gives 243–1040 mT in 3D, far from 50 mT. A single 30 mm long ring has 214 µT of curvature along its axis. Those three figures are recorded results and were not rerun. Two rings with a gap fix both:

| Part | Value |
|---|---|
| Magnets | 2 rings of 16 N52 bars, 3×3×15 mm, 32.4 g in total |
| Radius to bar centre | 20.51 mm (38 mm bore) |
| Gap between the rings | 5.04 mm |
| Field with perfect parts | 49.99 mT, 3.11 µT standard deviation |
| Shim coils | 8 loops of 30 turns, 10 mm across, at 16.5 mm radius |
| Each coil | 0.32 Ω, 11.7 µH, up to 0.274 mT per amp |

Yield over 50 simulated builds, after one fixed shim:

| Build quality | Strength / angle / position | Typical error left | Yield |
|---|---|---|---|
| Precision | 0.5% / 0.5° / 0.02 mm | 8.39 µT | **76%** |
| Standard | 1% / 1° / 0.05 mm | 15.63 µT | 20% |
| Budget | 2% / 1° / 0.10 mm | 22.83 µT | 4% |

The coils use about 18 mW in a typical precision build.

## Closed-loop stress test

This 200 ms run combines the 3D magnet and coils with laser heating, 50 µT of outside interference, 2 µT of 50 Hz hum, 200 µT spikes and 16 Hall sensors with 100 nT of noise. A 1 mm mu-metal can blocks the imaging magnet's stray field by 61.2 dB, from 30 mT to 26 µT.

| Result | Shimming on | Shimming off |
|---|---|---|
| Time inside the masing limit | **89%** | 0% |
| Average error | 9.70 µT | 17.89 µT |
| Worst error | 16.55 µT | 28.51 µT |

At the end of the shimmed run the model gives a magnetic Q of 6107, a cooperativity of 1.09 (masing needs more than 1), a 132 K amplifier noise temperature and a 78.6 dB signal-to-noise ratio. This run uses the default cavity (Q = 10,000), which is better than either cavity in the next section.

> [!NOTE]
> `python scripts/real_3d_shimming_study.py` (removed) prints the yield table, this stress test and the imaging magnet check, then stops with `ValueError: Must satisfy 0 < r_diel_mm < r_shield_mm` in its cavity section. The cavity and coil figures below come from calling the same functions directly.

## Microwave cavity

`cavity_geometry.py` solves a shielded TE₀₁δ resonator, a ceramic puck inside a copper can, for the 38 mm bore:

| Property | TiO₂ puck | SrTiO₃ puck |
|---|---|---|
| Relative permittivity | 85 | 300 |
| Puck radius / height | 15.45 / 16 mm | 6.885 / 10 mm |
| Shield radius / outer diameter | 16.5 / 35.0 mm | 15 / 32.0 mm |
| Frequency | 1.459 GHz | 1.479 GHz |
| Mode volume | 1.96 cm³ | 0.32 cm³ |
| Q unloaded / loaded | 6,947 / 4,632 | 3,175 / 2,117 |
| Cooperativity at 0.6 / 3 / 10 ppm NV⁻ | 0.31 / 1.67 / 5.54 | 0.89 / 4.71 / 15.63 |
| Passes the masing threshold at | 10 ppm, not at 3 ppm | 3 and 10 ppm |

Both have a thermal resistance of 3.1 °C/W. Neither reaches the hardware target of Q₀ ≥ 10,000.

**The TiO₂ cavity and the shim coils do not fit together as drawn.** The can's outer radius is 17.5 mm, but the coils are modelled at 16.5 mm.

An older TiO₂ design with a 15 mm shield and a 14.5 mm puck resonates at 1.548 GHz. Its published Q of 11,281 and volume of 1.48 cm³ came from leaving out losses in the end caps.

## Imaging magnet and coil

A flat spiral coil on the skin makes a field pointing into the body. To pick up a signal, the magnet's field must point across it.

| Magnet and coil | Useful coil field at 15 mm | Signal-to-noise at 10 mm |
|---|---|---|
| Barrel magnet, spiral coil | 0.00 µT/A | 0 |
| Barrel magnet, butterfly coil | 32.41 µT/A | 2.44 |
| Marble magnet, spiral coil, 300 K, 0.5 mm slices | **74.05 µT/A** | 0.66 |
| Marble magnet, spiral coil, 200 K, 2 mm slices | **74.05 µT/A** | 3.55 |

The Marble magnet is a published three-block layout. Here it weighs 947 g and gives 45.1 mT at 15 mm depth, varying by 5,270 ppm over a 6 mm sphere.

## Signal and imaging studies

`scripts/breakthrough_validation_study.py` (removed) runs four studies. The background is in [ADR-034](adr/ADR-034-breakthrough-quantum-matched-mri-and-superradiant-twin.md).

### 1. A better first amplifier stage

Simulated signal-to-noise for muscle at 15 mm depth, with 3 mm voxels and 256 averages:

| Setup | SNR |
|---|---|
| Passive mixer (−6.5 dB, 1,862 K system noise), room temperature | 0.54 |
| Varactor up-converter (+28.3 dB, 19 K) with 64 echoes, room temperature | 7.80 |
| Same, with a 0.35 T pre-polarising pulse | 30.78 |
| Same pulse, with a superconducting YBCO coil at 77 K | 429.9 |

The last row needs liquid-nitrogen temperatures. It is not the room-temperature probe described elsewhere.

### 2. Maser dynamics

- With the default settings and full gain, the time-stepped model settles at 5.45 × 10⁹ photons. That agrees with the analytical formula to within 0.004%.
- With the TiO₂ cavity at 10 ppm it settles at 2.36 × 10¹⁰ photons, or 15 nW.
- After a 200 µs run, spins refilled by their neighbours still give about 2.8 µW.
- The study also models 100 W pump pulses, 200 µs long at 20 Hz.
- Passive spin squeezing gives no gain (0 dB). Driven cavity feedback reaches 17.5–23.5 dB in theory, with coherence stretched to 50–200 µs.

### 3. 3D imaging and reconstruction

The model includes the Marble magnet's uneven field (371.5 kHz peak to peak over 24 mm), the coil's direction and the gradients' curvature. The image is a synthetic phantom with a bleed, seen by the 77 K copper-coil setup:

| Reconstruction | Image quality (PSNR) |
|---|---|
| Plain FFT | 13.74 dB |
| FISTA-TV, uses the field model | 20.17 dB |
| MoDL, field model plus a trained network | 20.55 dB, and 2.1× higher contrast for the bleed |

The MoDL row is a recorded result. It needs training and was not rerun.

### 4. Reading the field without a coil

This option uses the diamond itself as the sensor. The metal around it adds magnetic noise, so a thin shield matters:

| Shield | Noise at the diamond | After a 15× flux concentrator |
|---|---|---|
| 2 µm silver | 20.9 fT/√Hz | 1.4 fT/√Hz |
| 1 mm solid copper | 467 fT/√Hz | 31 fT/√Hz |

With the silver shield, the concentrator, a 20× Q-boost and 10 K system noise, the model reaches 2.06 fT/√Hz (baseband FM) or 1.42 fT/√Hz (Floquet-dressed). It then beats a room-temperature coil below 448 kHz or 2.13 MHz. Without the boost and concentrator it reaches only 189 fT/√Hz.

## Physics regression tests

`tests/test_physics_regression.py` checks closed-form limits, scaling laws and qualitative dynamics of the models. It does not pin them against published numbers: the eight tests that claimed to were identities or bare thresholds and were removed on 2026-12-29. It has 27 tests in 7 classes:

| Quantity checked | Source | Test class |
|---|---|---|
| Electronic feedback: Q₀/(1−G) scales with Q₀ and rises with the loop gain | Wang et al. 2024 | `TestWang2024QBoost` |
| Amplifier noise at its analytical limits | Wang et al. 2024, Eq. 4 | `TestWang2024NoiseTemperature` |
| Absorbed light follows P·(1−e^(−αd)) | General | `TestBeerLambertAbsorption` |
| Dipolar refilling is a stretched exponential, α = 0.5, and a plain exponential at α = 1 | Kersten et al. 2026 | `TestKersten2026DipolarRefilling` |
| ν₋ = D − γₑB₀ matches the default cavity at 50 mT | Long et al. 2025 | `TestNVTransitionFrequency` |
| Cooperativity scales with Q and T₂*, and with the gain budget | All | `TestCooperativityScaling` |
| Hole burning and dipolar refilling in a parameter set like that of the paper | Kersten et al. 2026 | `TestKersten2026BurstDynamics` |

Other limits that the test suite enforces:

- The up-converter gives more than 25 dB of net gain with less than 30 K of noise, and the system noise stays under 110 K at 77 K (`tests/test_up_conversion.py`).
- The frequency-resolved and simple maser models agree on photon count within 30% for a single narrow line (`tests/test_spectral_maxwell_bloch.py`).

Related tests are in:

- `tests/test_maxwell_bloch.py`
- `tests/test_direct_nv_readout.py` (removed)
- `tests/test_mri_3d.py` (removed)
- `tests/test_snr_calculator.py` (removed)

With `loss_type = "physics"`, training adds gain and cooperativity penalties as plain numbers. No gradient flows through them, so they only change the weight of each batch.

## Controller speed

Recorded on a CPU with PyTorch 2.x and no CUDA: 300 runs per network after 20 warm-up passes. The target is a median under 1.0 ms for one field map, and all three meet it. The processor was not recorded.

| Network | Parameters | Median | 95th percentile |
|---|---|---|---|
| CNN | 32,872 | 0.28 ms | 1.35 ms |
| MLP | 2,262,920 | 0.14 ms | 0.27 ms |
| LSTM | 881,640 | 0.46 ms | 1.62 ms |

One `ShimmingEnv.step()` takes about 0.030 ms on average over 100 steps. Run `make benchmark` for figures on your own computer. These are PC timings, not timings on the shim controller board.

## Figures that changed

| Figure | Older value | Now | Reason |
|---|---|---|---|
| 3D yield, precision build | 98.0%, 6.80 µT, 16 mW | 76%, 8.39 µT, 18 mW | Shim coils moved from 15.5 mm to 16.5 mm radius, because they collided with the cavity wall |
| 3D yield, standard build | 36% | 20% | Same |
| Closed-loop time in range | 97.0%, 8.46 µT | 89%, 9.70 µT | Same |
| Coil strength | 0.354 mT/A | 0.274 mT/A | Same |
| Cooperativity in that run | 1.23 | 1.09 | Same |
| Noise temperature and SNR in that run | 206.6 K, 75.9 dB | 132 K, 78.6 dB | Not traced |
| 3D field with perfect parts | 49.96 mT, 3.63 µT | 49.99 mT, 3.11 µT | Not traced |
| 2D yield, 8 segments | 1.5% / 0% / 0% | 93% / 48.5% / 29.5% | Not traced |
| 2D yield, 16 segments | 62% / 5.5% / 2.5% | 100% / 99% / 89% | Not traced |
| 2D yield, 24 segments | 82% / 15% / 5.5% | 100% / 100% / 96.5% | Not traced |
| Cooperativity of the two cavities at 3–10 ppm | 3.58–17.33 | 1.67–15.63 | Not traced |
| Photons with the TiO₂ cavity | 4.25 × 10¹⁰ (−47.7 dBm) | 2.36 × 10¹⁰ (−48.2 dBm) | Not traced |
| Refilled burst power | 6.55 µW | 2.80 µW | Not traced |
| Driven squeezing | 20.8–28.4 dB | 17.5–23.5 dB | Not traced |

Setting the coil radius back to 15.5 mm gives the older 98%, 36% and 97.0% again. The 2D yields are listed in the order precision / standard / budget. The earlier conclusion that an 8-segment magnet could never be shimmed into range rested on the older 2D values.
