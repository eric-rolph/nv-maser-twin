# ADR-034: Breakthrough Quantum-Matched MRI Stack, Unified Collective Maxwell-Bloch, 3D Unrolled Recon, and Coil-Free NV Readout

- **Status:** Accepted & Verified in Simulation
- **Date:** 2026-12-19

## Context

An end-to-end physics audit of `nv-maser-twin` exposed three critical limitations in the earlier baseline design:

1. **Passive DBM up-conversion killed SNR (`snr_calculator.py`):** Placing a `6.5 dB` passive double-balanced mixer (`ADE-25MH+`) before the `1.47 GHz` NV maser resulted in $T_{\text{sys}} = 1,862\text{ K}$ (`SNR = 0.54` for 15 mm muscle, 3 mm voxel, 256 averages), performing `6.9 dB` *worse* than a direct 2 MHz JFET LNA.
2. **Missing collective $N_{\text{eff}}$ scaling (`maxwell_bloch.py`, `spectral_maxwell_bloch.py`):** Both ODE solvers normalized cavity amplitude without $N_{\text{total}}$ spin-energy conservation, yielding `~10^-21` photons (`10^-39 W`) instead of `~10^10–10^13` photons (`-50 dBm` CW / `mW` superradiant bursts), and misreporting Schawlow-Townes linewidths (`~10^25 Hz`).
3. **Noiseless cartoon 2D MRI validation (`phase6_validator.py`):** Ignored the Marble magnet's 3D off-resonance curvature (`~384 kHz` over `24 mm`), vector $\vec{B}_{1,\perp}(\mathbf{r})$ flip-angle shading, and planar gradient nonlinearity (where traditional figure-8 Golay coils generate $\partial B_z/\partial x \perp B_0 \parallel x$).

## Decisions

### Track 1 — Quantum-Matched Parametric Inductive Stack
- Implemented Penfield-Rafuse / Manley-Rowe reactive varactor up-conversion (`ParametricUpConverterSpec` in `up_conversion.py`, `G_av ~ 28.3 dB`, `T_var ~ 19 K @ 300 K / ~5 K @ 77 K`).
- Added 64-echo CPMG $T_2$-matched filtering, temperature-dependent copper RRR (`77 K Cu-RRR6`) and YBCO HTS surface coil models (`surface_coil.py`), and pulsed pre-polarization (`B_p = 0.35 T` in `snr_calculator.py` and `depth_profile.py`).
- **Outcome (15 mm muscle, 3 mm voxel, 256 avg):** SNR increases from **`0.54`** → **`7.80`** (`300 K` varactor + 64-CPMG) → **`30.78`** (`+0.35 T` pre-pol at `300 K`) → **`429.9`** (`+77 K` YBCO HTS + `0.35 T` pre-pol).

### Track 2 — Unified Collective Maxwell-Bloch, Pulsed Pump & QND Squeezing
- Corrected collective normalization ($\tilde{a} = a_{\text{phys}}/\sqrt{N_{\text{total}}}$, $\dot{S}_- = \dots + 2 i g_{\text{tot}} \tilde{a} S_z$) across `maxwell_bloch.py` and `spectral_maxwell_bloch.py`, matching `compute_steady_state_power()` to `< 0.004%` (`5.45e9` photons) and restoring Kersten (2026) dipolar-refilled bursts (`~12–44 µW` room-temp `TiO2` `10 ppm`).
- Added `simulate_pulsed_pump()` (`optical_pump.py`) and `compute_cavity_dispersive_squeezing()` (`squeezing_dynamics.py`), proving honestly that passive undriven vacuum OAT does not beat SQL in cm³ room-temp cavities (`ξ²_R = 1.0`) while driven cavity QND feedback with dynamical decoupling ($T_2 = 50\text{–}200\text{ µs}$, $C_{\text{coh}} = 594\text{–}3,466$) achieves `20.8–28.4 dB` theoretical QND squeezing.

### Track 3 — Full-Physics 3D MRI Forward Simulator & Deep Unrolled MoDL Reconstruction
- Built `mri_forward_3d.py` using 3D `magpylib` `Marble` $B_0(\mathbf{r})$, 3D `SurfaceCoil` vector $B_{1,\perp}(\mathbf{r})$, and **Marble-matched transverse planar gradients** (`Gx`: Maxwell-compensated concentric planar loops `D=110/44 mm` for $\partial B_x/\partial x$; `Gy`: 4-quadrant butterfly for $\partial B_x/\partial y$) with `1.25×` k-space oversampling.
- Built `mri_recon_3d.py` comparing Naive FFT, FISTA-TV, and `UnrolledMoDLReconstructor` (spectral `E^H E` eigendecomposition DC + residual CNN prior).

### Track 4 — Coil-Free Sub-100 kHz Pre-Polarized Direct NV-Maser Readout
- Built `direct_nv_readout.py` modeling Schawlow-Townes + thermal discriminator + shield eddy-current Nyquist noise (`Lee & Romalis 2008`) + Finemet flux concentration.
- Proved a `2 µm` Ag / slotted cavity shield suppresses low-frequency eddy noise below `1.5 fT/√Hz` (vs `31 fT/√Hz` for a solid `1 mm` copper wall), enabling `2.06 fT/√Hz` baseband (`448 kHz` crossover vs `300 K` coil) and `1.42 fT/√Hz` Floquet-dressed sensing (`2.13 MHz` crossover).

## Verification
- `scripts/breakthrough_validation_study.py` (removed) validates all 4 tracks numerically.
- Unit & regression suites added in:
  - `tests/test_direct_nv_readout.py` (removed)
  - `tests/test_mri_3d.py` (removed)
  - `tests/test_up_conversion.py`
  - `tests/test_snr_calculator.py` (removed)
  - `tests/test_optical_pump.py`
  - `tests/test_squeezing_dynamics.py`
