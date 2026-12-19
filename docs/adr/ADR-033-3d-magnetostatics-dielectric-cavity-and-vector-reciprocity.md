# ADR-033: 3D Split-Ring Magnetostatics, Dielectric Cavity EM, and Vector Reciprocity

**Status:** Accepted  
**Date:** 2026-12-19  
**Context:** Full-stack physics audit of `nv-maser-twin` and `nv-maser-hardware`

---

## Context

An end-to-end physical audit against `magpylib` 3D magnetostatics and cylindrical
electromagnetic cavity theory exposed four critical modeling gaps:

1. **Missing $\hbar \sigma_2$ in `cavity.compute_magnetic_q()`** — returned `4.1e-31`
   instead of `~7,788` (off by $2/\hbar \approx 1.9\times 10^{34}$), causing
   `FieldEnvironment` and `ProbeShimmingEnv` to report `maser_noise_temperature_k = 0.0 K`.
2. **Halbach bore scale & finite-length curvature** — `R_in = 7 mm, R_out = 15 mm` N52
   yielded `243–1040 mT` in 3D (nowhere near `50 mT / 1.47 GHz`) and lacked space for a
   `1.47 GHz` cavity; an unsplit finite 30 mm cylinder exhibited `214 µT` midplane saddle error.
3. **Idealized `0.5 cm³ / Q=10,000` cavity placeholder** — lacked a solved $\text{TE}_{01\delta}$
   dielectric resonator fitting inside the Halbach bore.
4. **Vector $\vec{B}_1 \perp \vec{B}_0$ dead zone** — pairing an axial barrel ($B_0 \parallel z$)
   with a flat spiral surface coil ($B_1 \parallel z$) gives $B_{1,\perp} = |\vec{B}_1 \times \vec{B}_0| / |\vec{B}_0| = 0$
   on axis.

## Decision

1. Fix `cavity.compute_magnetic_q()` with $\hbar \sigma_2$ (`_SIGMA_2 = 0.5`) and evaluate
   `maser_noise_temperature_k` in `FieldEnvironment` using unloaded $Q_0 = Q_L (1 + \beta)$.
2. Introduce `src/nv_maser/physics/halbach_3d.py` with a `magpylib`-validated **3D split-ring
   Halbach** (`2×16` `3×3×15 mm` N52 at `r_mid = 20.51 mm`, `gap = 5.04 mm` → `49.96 mT`, `3.63 µT`
   ideal std, `38 mm` clear bore) and **8 × 30-turn Biot-Savart shim coils** (`98.0%` precision mase yield).
3. Introduce `src/nv_maser/physics/cavity_geometry.py` solving coupled cylindrical
   $\text{TE}_{01\delta}$ eigenvalues, $V_{\text{mode}}$, $\eta_{\text{fill}}$, $Q_0$, and diamond thermal
   resistance inside the `38 mm` bore (`TiO₂`: $Q_0 = 11,281, V_m = 1.48\text{ cm}^3$;
   `SrTiO₃`: $Q_0 = 3,302, V_m = 0.30\text{ cm}^3$; both mase cleanly at `3–10 ppm` NV⁻).
4. Add `b1_vector_on_axis()`, `effective_b1_perp()`, `"butterfly"` coil geometry, and
   `MarbleMagnetConfig` ($B_0 \parallel x$, `45.1 mT @ 15 mm`, $B_1 \perp B_0$) across
   `surface_coil.py`, `single_sided_magnet.py`, `depth_profile.py`, `snr_calculator.py`, and `probe.py`.
5. Smooth transient disturbance patterns in `disturbance.py` with a spatial Gaussian filter
   consistent with free-space magnetostatics.

## Consequences

- `nv-maser-hardware` CAD (`cad/maser-halbach/`, `cad/cavity/`, `cad/imaging-magnet/`),
  mechanical BOM, and calibration `.npz` maps now reflect physically buildable `50 mT` / `1.47 GHz`
  and $B_1 \perp B_0$ geometries.
- Opt-in `use_vector_reciprocity=False` defaults preserve 100% backward compatibility with
  existing unit tests while enabling true vector NMR sensitivity analysis.
