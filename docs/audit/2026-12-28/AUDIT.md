# Audit of nv-maser-twin and nv-maser-hardware, 28 December 2026

Seven independent read-only reviews of both repositories at `main` (twin `a24b08a`, hardware `2fbb9d8`). Nothing was changed during the audit. Each finding was checked by its reviewer with a small computation, a derivation or a primary source; the evidence is quoted below as the reviewer wrote it.

Path prefixes: `twin:` is this repository, `hardware:` is nv-maser-hardware, `scratch:` is a temporary folder with the reviewer's reproduction script (not kept in the repository).

The findings led to the design-basis work in [`docs/design-basis/`](../../design-basis/). Read that for what was decided; this file records what was found.

## Totals

| Severity | Findings |
|---|---|
| critical | 9 |
| high | 51 |
| medium | 38 |
| low | 9 |

## Maser core physics (twin)

Scope: twin maser core (cavity.py, amplifier.py, maxwell_bloch.py, spectral_maxwell_bloch.py, superradiance.py, q_boost.py, quantum_noise.py, maser_gain*.py, optical/pulsed pump, the maser parts of signal_chain/snr_calculator/environment, matching config). Read-only: both advance worktrees are still clean. All numbers below were computed with the twin venv against the advance sources or against two scratch copies (patch applied; self-consistent variant) under scratch:audit_core (e.g. scratch:audit_core/patched_numbers.py and scratch:audit_core/noise_checks.py). Literature was checked against primary text: Breeze 2018 (arXiv:1710.07726 PDF text) and Wang 2024 (arXiv:2312.15620 HTML, raw LaTeX of Eq. 1-4 and Methods).

Headlines:
1. The design point cannot mase. At 50 mT the optically pumped |0> state is the lower level of the 1.47 GHz transition, so pumping gives absorption (mode cooling), not gain. Inversion needs B above 102.4 mT; 154.9 mT keeps the 1.47 GHz cavity. This affects both repos.
2. The two threshold criteria in the twin disagree by exactly 4x. Root causes: g0 lacks the S=1 matrix element (C is 2x high) and the magnetic-Q formula has a factor 1/2 that is not in Wang Eq. 1 (Q_L/Q_m is 2x low). Four one-line changes make cavity C = Maxwell-Bloch C = Q_L/Q_m and amplifier power = Maxwell-Bloch power (verified in a scratch copy).
3. Uncommitted patch: it applies cleanly to this branch. Hunks 1 (g0), 3 (P_out), 4 (detuning) and 5 (preset) are acceptable; hunk 2 (4 -> 2) must be dropped. Combined with hunk 1 it double counts sigma_2, leaves cavity.py a factor 2 away from the Maxwell-Bloch modules, and breaks 15 tests (2 in test_cavity.py, 13 in test_phase1_validator.py) out of 1,175 in the 30 maser-related test files I ran; the baseline had 0 failures in the 23 files run on both. The other 56 test files and the full suite were not run.
4. Other verified defects: default Maxwell-Bloch settings report a transient 27 orders of magnitude below steady state; masing yields come from a hand-set constant unrelated to the cavity model; noise-temperature and quantum-noise chains are optimistic by 1-3 orders; saturation power is about 70 dB too low; the gain-bandwidth check ignores gain narrowing.

Consequence for the roadmap: with sigma_2 and the 14N hyperfine fraction included, the default design has C about 0.86 at perfect field uniformity, and a room-temperature reflection maser at beta=1 has T_a of at least 300 K, worse than a 75 K LNA.

Sources: https://arxiv.org/abs/1710.07726 , https://arxiv.org/abs/2312.15620 , https://arxiv.org/abs/2110.12105 , https://arxiv.org/abs/2203.03462 , https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12241473/

| # | Severity | Kind | Finding |
|---|---|---|---|
| 1 | critical | physics-error | No population inversion at the 50 mT / 1.47 GHz operating point: pumped /0> is the lower level, so the NV ensemble absorbs |
| 2 | high | physics-error | Cooperativity and magnetic-Q thresholds disagree by exactly 4x: g0 lacks the S=1 matrix element and Q_m has a factor 1/2 that is not in Wang Eq. 1 |
| 3 | high | physics-error | PATCH VERDICT hunk 2 (cooperativity 4 -> 2): reject; it double counts sigma_2 and breaks 15 tests |
| 4 | high | bug | Default Maxwell-Bloch settings return a transient, not a steady state; results depend on the solver because the model has no noise floor |
| 5 | high | inconsistency | Three unreconciled masing criteria; reported yields come from a hand-set constant, and the environment counts field broadening twice |
| 6 | high | physics-error | Maser amplifier noise temperature is evaluated outside its valid regime, mapped to 0 K when gain is absent, defaulted to 5 K, and made to vanish by Q-boost |
| 7 | high | physics-error | Quantum-noise module ignores thermal photons at room temperature and treats an oscillator's carrier-to-noise ratio as amplifier gain |
| 8 | medium | physics-error | PATCH VERDICT hunk 1 (g0 gains sqrt(sigma_2) = 1/sqrt2): accept, but only together with hunk 3 and not with hunk 2 |
| 9 | medium | bug | PATCH VERDICT hunk 3 (P_out uses 1 - 1/C instead of p0 - 1/C): accept; it fixes a real double count of pump efficiency |
| 10 | medium | missing-feature | PATCH VERDICT hunk 4 (detuning de-rating): formula is correct, but nothing calls it and nothing tests it |
| 11 | medium | physics-error | Saturation power is about 70 dB too low; the config's default probe power wipes out the gain |
| 12 | medium | inconsistency | Gain-bandwidth check uses the cold-cavity linewidth and ignores the twin's own gain-narrowing law |
| 13 | medium | physics-error | Inversion supply is optimistic: recovery rate ignores the pump, pump saturation ignores cycles per polarisation, N_eff omits the hyperfine fraction, and T2* is held fixed with density |
| 14 | medium | bug | Spectral Maxwell-Bloch: lineshape applied twice, t2_echo_us documented but never used, dipolar refill depends on step size |
| 15 | medium | physics-error | Signal-chain maser emission power breaks photon conservation and the coupling fraction |
| 16 | low | missing-test | PATCH VERDICT hunk 5 (nested_50mt magnet preset): harmless addition; field claim roughly met, depth and uniformity claims not, and it is unused and untested |
| 17 | low | docs | 'Validated against Wang 2024' values are back-fitted at the wrong frequency and medium; no tight literature benchmarks or cross-module invariant tests |
| 18 | low | bug | Smaller verified defects in the maser core |

### Maser core physics 1: No population inversion at the 50 mT / 1.47 GHz operating point: pumped |0> is the lower level, so the NV ensemble absorbs

- **Severity:** critical. **Kind:** physics-error. **Effort:** L. **Confidence:** high (0.95).
- **Files:** `twin:src/nv_maser/config.py:47`, `twin:src/nv_maser/config.py:361-367`, `twin:src/nv_maser/physics/nv_spin.py:14-17`, `twin:src/nv_maser/physics/nv_spin.py:51-52`, `twin:src/nv_maser/physics/amplifier.py:216-219`, `twin:docs/adr/ADR-014-maser-amplifier-magnetic-q-noise-temperature.md:120-132`, `hardware:AGENTS.md:104`, `hardware:docs/plans/phase0-1-build-plan.md:81-82`, `hardware:docs/SUBSYSTEMS.md:31`

**Evidence.** nv_spin.py's own level table gives E(|0>)=0 and E(|-1>)=D-gamma*B=+1.469 GHz at 50 mT, so the optically pumped |0> state is the LOWER level of the 1.47 GHz line. Exact spin-1 diagonalisation (scratch levels.py): at 50 mT the eigenstate with |0> character is the lowest level for the aligned and the 109.47 deg orientations. At 154.9 mT (aligned) |0> lies 1.471 GHz above |-1>; the level crossing is at D/gamma = 102.4 mT. ADR-014's table lists the 'lower lasing state' at +1.47 GHz above the 'upper lasing state' at 0 and still concludes inversion. Breeze 2018 (arXiv:1710.07726) states inversion needs fields above about 102.5 mT, where "the energy of the |-1> sub-level dips below that of the |0> state"; they ran at 430 mT / 9.22 GHz. Below the crossing, pumped NV ensembles have been shown to cool a cavity mode (Ng et al. APL 2021: 188 K; Fahey et al. PR Applied 2023: about 150 K). The 1.45 GHz maser the twin cites (Long 2025) uses pentacene, which inverts at zero field. No code checks level ordering: transition_frequencies returns D-gamma*B, which goes negative above 102.4 mT, so the inverted regime cannot be represented. The hardware build plan verifies ODMR at 50 mT and then steps pump power 'toward threshold', which cannot be reached.

**Proposed fix.** 1) nv_spin: add a function returning f=|gamma*B-D| and inversion_sign (+1 only if gamma*B>D for the aligned class); make compute_n_effective, compute_magnetic_q and the threshold report an absorber (not masing) when the sign is negative, with a clear message in phase1_validator. 2) Rebase defaults to an invertible point that keeps the 1.47 GHz cavity and RF chain: B_maser = (D+f)/gamma = 154.86 mT, f = gamma*B-D. Note df/dB changes sign and the same absolute field tolerance becomes 73 ppm instead of 227 ppm; regenerate Halbach presets, calibration maps and RESULTS. 3) Hardware: re-specify the maser ring for about 155 mT in the 38 mm bore; update AGENTS.md:104 and the Phase 1 gate. 4) Alternative that keeps 50 mT: re-scope the stage as a spin refrigerator (mode cooling) or use a zero-field gain medium.

### Maser core physics 2: Cooperativity and magnetic-Q thresholds disagree by exactly 4x: g0 lacks the S=1 matrix element and Q_m has a factor 1/2 that is not in Wang Eq. 1

- **Severity:** high. **Kind:** physics-error. **Effort:** S for code, M for tests and docs. **Confidence:** high (0.9).
- **Files:** `twin:src/nv_maser/physics/cavity.py:105-109`, `twin:src/nv_maser/physics/cavity.py:170`, `twin:src/nv_maser/physics/cavity.py:288`, `twin:src/nv_maser/physics/amplifier.py:195-198`, `twin:docs/adr/ADR-014-maser-amplifier-magnetic-q-noise-temperature.md:102-116`, `twin:docs/research/four_papers_analysis.md:57`, `twin:tests/test_amplifier.py:64-78`, `twin:tests/test_amplifier.py:176-181`, `twin:docs/RESULTS.md:110`

**Evidence.** Default config: C(gain_budget=1, linewidth 1/(pi T2*)) = 5.136 while Q_L/Q_m = 1.284; ratio 4.000000000000001. ADR-014 calls the two criteria equivalent. (a) Wang 2024 Eq. 1 (arXiv:2312.15620, raw LaTeX) is Q_m = 1/(gamma_e^2 mu_0 hbar Delta_n sigma^2 eta T_2) with sigma^2=0.5 and no factor 2. The paper's parameters (Delta_n=3.3e20 m^-3, eta=0.027, T2=4.24 us) give 1.29e4, matching its quoted 1.3e4; the twin returns 2.58e4 (ratio 2.0000). With the repo's own wangpaper_* test fixtures the twin predicts -2.56 dB and T_a=NaN for an amplifier the paper calculates at 14.8 dB; removing '/ 2.0' gives 15.33 dB and 125 kHz (paper: 14.8 dB, 0.13 MHz). The existing test only asserts 1e3 < Q_m < 1e6. (b) <0|Sx|-1> = 1/sqrt(2), so g0 = gamma_e*B_zpf/sqrt(2); the code uses gamma_e*B_zpf (cavity.py:36 defines _SIGMA_2 but does not apply it to g0). So C is 2x too high and Q_L/Q_m 2x too low. Effect: for one configuration (Q_L=1900) the Maxwell-Bloch solver reports +32.4 dB gain and the Wang-formula route -9.8 dB. RESULTS.md cooperativities (0.31/1.67/5.54, 0.89/4.71/15.63, closed-loop 1.09) are 2x optimistic.

**Proposed fix.** cavity.py:109 -> g0_hz = gamma_e_hz * b_zpf * math.sqrt(_SIGMA_2). Drop '/ 2.0' at cavity.py:288 and amplifier.py:197. Keep the 4 at cavity.py:170. Verified in a scratch copy: cavity C = Maxwell-Bloch C = Q_L/Q_m = 2.56813 at gain_budget 1, and the Wang-route gain equals C^2/(1-C)^2. Nine tests pin the old numbers and need re-derived expectations: test_cavity (test_default_config_still_mases, test_magnetic_q_matches_wang_scale_and_amplifier_module), test_phase1_validator (test_q_ratio_approx, test_cooperativity_approx, test_lower_cavity_q_makes_oscillation_harder), test_maser_gain_frequency TestGainCurveFromMBResult (4 tests). Add an invariant test C == Q_L/Q_m and a tight Wang benchmark (Q_m = 1.29e4 within 3%). Regenerate the RESULTS tables.

### Maser core physics 3: PATCH VERDICT hunk 2 (cooperativity 4 -> 2): reject; it double counts sigma_2 and breaks 15 tests

- **Severity:** high. **Kind:** physics-error. **Effort:** S. **Confidence:** high (0.9).
- **Files:** `scratch:twin-uncommitted.diff:98-110`, `scratch:twin-uncommitted.diff:152-162`, `twin:src/nv_maser/physics/maxwell_bloch.py:136-142`, `twin:src/nv_maser/physics/maxwell_bloch.py:207`, `twin:src/nv_maser/physics/maxwell_bloch.py:330`, `twin:src/nv_maser/physics/spectral_maxwell_bloch.py:248`, `twin:src/nv_maser/physics/squeezing_dynamics.py:930`, `twin:tests/test_cavity.py:157-163`, `twin:tests/test_phase1_validator.py:283`

**Evidence.** The hunk's identity '2 g_N^2 = 4 g_N^2 S_z0 with S_z0 = 1/2' does not hold in this code base. N_eff = N_total * pump_efficiency is already the population difference (2*N_total*S_z0), and the collective ODE has its threshold at 8 g_tot^2 S_z0/(kappa_c kappa_s) = 4 g0^2 N_eff/(kappa_c kappa_s) = 1; the numeric steady state matches (gamma/2kappa) N_eff (1 - 1/C) with the factor 4. Breeze Eq. 4 uses the same convention (S_z = N_e - N_g = kappa_s kappa_c/4 g_s^2). The claimed identity with Q_L/Q_m holds only because the twin's Q_m carries the spurious 1/2. A factor 2 is correct only with bare g0 (Wang's Methods convention), so hunks 1 and 2 are alternatives, not a pair. With the full patch applied: cavity C = 1.284 but Maxwell-Bloch C = 2.568 for the same config (four code sites still use 4). At gain_budget 0.5 cavity.py says C = 0.642, masing False, P_out 0, while the Maxwell-Bloch solver oscillates at 3.36e-10 W. Tests on a scratch copy: 15 failures in 1,175 tests (30 files); baseline 0. Failures: test_cavity.py::TestMaserThreshold::test_cooperativity_formula, ::TestOrientationFraction::test_default_config_still_mases, and 13 in test_phase1_validator.py (the default milestone no longer closes).

**Proposed fix.** Drop this hunk and keep 4 at cavity.py:170. Get C == Q_L/Q_m by removing '/ 2.0' from compute_magnetic_q in cavity.py and amplifier.py instead. If the Wang convention (bare g0, factor 2) is preferred, then drop hunk 1 and change maxwell_bloch.py, spectral_maxwell_bloch.py and squeezing_dynamics.py in the same commit.

### Maser core physics 4: Default Maxwell-Bloch settings return a transient, not a steady state; results depend on the solver because the model has no noise floor

- **Severity:** high. **Kind:** bug. **Effort:** M. **Confidence:** high (0.9).
- **Files:** `twin:src/nv_maser/config.py:988-1001`, `twin:src/nv_maser/physics/maxwell_bloch.py:218-220`, `twin:src/nv_maser/physics/maxwell_bloch.py:241-249`, `twin:src/nv_maser/physics/quantum_noise.py:256-260`

**Evidence.** Default MaxwellBlochConfig (t_max 100 us, RK45) on the default config (C=5.1): steady_state_photons = 3.7e-18, P_out = 1.6e-36 W, inversion -0.027, against the analytic 2.451e-9 W (5.45e9 photons). LSODA with the same settings gives 6.1e-40 W. The window is 50x shorter than T1 = 5 ms; the result reaches 0.91x of analytic at 10 ms, 0.999x at 30 ms and 1.000x at 60 ms. Between relaxation spikes the noiseless field falls to about 1e-30 photons, so regrowth depends on tolerances: BDF, an advertised solver_method, ends at about 1e-56 W with the inversion back at its pumped value for every t_max up to 100 ms (config with pump 0.639, gain_budget 0.857, C=5.6). Downstream with defaults: Schawlow-Townes linewidth 3.0e22 Hz, RIN floor 8e17 per Hz, phase noise +217 dBc/Hz at 1 Hz.

**Proposed fix.** Default t_max to at least 10*T1 and default to LSODA. Add a thermal seed so the photon number cannot fall below about n_th (for example a constant drive of amplitude sqrt(n_th)*kappa_c/2). Check convergence (windowed mean changes by under 1%) and return a converged flag or raise. Test each advertised solver. Add a test that the default numeric power equals the analytic value within 1%.

### Maser core physics 5: Three unreconciled masing criteria; reported yields come from a hand-set constant, and the environment counts field broadening twice

- **Severity:** high. **Kind:** inconsistency. **Effort:** M. **Confidence:** high (0.9).
- **Files:** `twin:src/nv_maser/physics/maser_gain.py:106-120`, `twin:src/nv_maser/config.py:369-379`, `twin:src/nv_maser/physics/closed_loop.py:296-297`, `twin:src/nv_maser/physics/environment.py:333-351`, `twin:src/nv_maser/physics/cavity.py:203-212`, `twin:docs/RESULTS.md:20`

**Evidence.** The masing flag behind 'yield' and 'time inside the masing limit' is gain_budget >= min_gain_budget, a free constant of 0.5; its docstring says it depends on Q, density and pump, but nothing computes it. Separately the environment multiplies N_eff by gain_budget and also divides by the broadened linewidth, so its cooperativity equals gain_budget times the Maxwell-Bloch cooperativity in the same report: 4.82 vs 5.63 at budget 0.857, 1.64 vs 3.28 at 0.499, 0.348 vs 1.512 at 0.230. One report at 38 uT field spread says masing=False (budget), cooperativity 0.35, and Maxwell-Bloch cooperativity 1.51 with 3.0e-10 W output. In the other direction, the TiO2 hardware cavity (Q_L 4632, 1.957 cm3, fill 0.0023) has C = 0.70 at perfect uniformity (0.35 after the sigma_2 fix) and cannot mase at default density, yet the budget flag says masing whenever the budget is 0.5 or more. The '11.36 uT, 227 ppm' limit is therefore not derived from the cavity model: 1/C gives 47 uT (branch formula), 17.8 uT (sigma_2-corrected, pump 0.5) or 25.9 uT (pump 0.64).

**Proposed fix.** Use one criterion: masing if and only if C_eff > 1, where C_eff = C(perfect field) times the spectral overlap, applied once. Either de-rate N and pass the homogeneous linewidth, or pass the broadened linewidth with full N. Replace the config constant by a derived property min_gain_budget = 1/C(perfect field), meaning never when it is 1 or more. Have MaserMetrics.masing and the closed-loop yield use it, then regenerate the yield tables.

### Maser core physics 6: Maser amplifier noise temperature is evaluated outside its valid regime, mapped to 0 K when gain is absent, defaulted to 5 K, and made to vanish by Q-boost

- **Severity:** high. **Kind:** physics-error. **Effort:** M. **Confidence:** high (0.85).
- **Files:** `twin:src/nv_maser/physics/amplifier.py:242-284`, `twin:src/nv_maser/physics/amplifier.py:498-527`, `twin:src/nv_maser/physics/signal_chain.py:207-241`, `twin:src/nv_maser/physics/snr_calculator.py:338-353`, `twin:src/nv_maser/physics/q_boost.py:23-44`, `twin:src/nv_maser/physics/q_boost.py:188-226`, `twin:docs/RESULTS.md:93`, `twin:tests/test_physics_regression.py:102-146`

**Evidence.** (a) T_a = Q_m/(Q0-Q_m)*T_bath + Q0/(Q0-Q_m)*T_s is the high-gain limit of a reflection amplifier, valid for Q_L < Q_m < Q0. Its minimum, at threshold, is T_bath/beta + (1+beta)|T_s|/beta = 300.2 K at beta=1. The code returns finite values in the oscillating regime: 191.5 K by default (Q_m 7788 below Q_L 1e4) and the 132 K in RESULTS.md (Q_m 6107). It labels the Q_m >= Q0 branch 'oscillation threshold'; that branch is in fact no net gain. (b) snr_calculator turns that inf into 0 K, so a maser with too little spin gain (Q_m 25000 above Q0 20000, or 1e9) counts as noiseless. (c) The default t_maser_k = 5 K is attributed to Wang 2024, which reports about 172 K at a 290 K bath; the repo's own note four_papers_analysis.md:47 says 172 K. (d) Q-boost scales Q0 as well, so wall noise disappears: T_a goes from 555 K to 0.49 K as the loop gain goes from 0.5 to 0.999, and Wang's amplifier with boost 59 comes out at 3.2 K. A feedback loop adds noise and cannot cool wall loss. (e) For Wang's inputs the implemented formula gives 419.5 K, the exact finite-gain expression about 406 K and the paper's approximate Eq. 4 172 K; the regression class named after Eq. 4 only tests algebraic limits.

**Proposed fix.** Guard the regime: NaN or raise when Q_m <= Q_L, +inf when Q_m >= Q0, and never map inf to 0. Implement the exact form T_a = 4(1/Q_e)[T_bath/Q0 + |T_s|/Q_m]/(1/Q_e - 1/Q0 + 1/Q_m)^2. Remove the 5 K default and compute from config, exposing the T_bath/beta floor. For Q-boost keep Q0 physical and add a feedback-noise term. Add a numeric Wang benchmark.

### Maser core physics 7: Quantum-noise module ignores thermal photons at room temperature and treats an oscillator's carrier-to-noise ratio as amplifier gain

- **Severity:** high. **Kind:** physics-error. **Effort:** M. **Confidence:** high (0.85).
- **Files:** `twin:src/nv_maser/physics/quantum_noise.py:224-260`, `twin:src/nv_maser/physics/quantum_noise.py:289-318`, `twin:src/nv_maser/physics/quantum_noise.py:367-418`, `twin:src/nv_maser/physics/signal_chain.py:244-275`, `twin:src/nv_maser/physics/signal_chain.py:336-355`, `twin:src/nv_maser/physics/sensitivity.py:223-258`, `twin:src/nv_maser/physics/stability.py:168-192`

**Evidence.** At 1.47 GHz and 300 K the thermal occupation is 4,252 photons against n_sp = 1.5. The Schawlow-Townes linewidth, phase noise, RIN and noise temperature all use n_sp alone, which is 34.5 dB optimistic, and omit the bad-cavity factor (kappa_s/(kappa_c+kappa_s))^2 = 0.47. For the converged default (5.45e9 photons) the module gives 2.0e-5 Hz where the thermal form gives 2.7e-2 Hz. The noise temperature hbar*omega*n_sp/k_B = 0.106 K is then used as the maser's amplifier noise in the Friis cascade, while amplifier.py gives 191 to 300 K for the same device. The Friis 'gain' is P_out/(k_B*T_maser*B) = 1.7e12 (122 dB), which is a CW oscillator's carrier-to-noise ratio, and yields a reported 'quantum advantage' of 82.3 dB. sensitivity.py and stability.py inherit these values.

**Proposed fix.** Replace n_sp by n_sp + n_th(T, f) and multiply the linewidth by the bad-cavity factor. Take T_maser from the amplifier noise model. Take the Friis gain from compute_maser_gain, valid only below threshold, and return NaN when oscillating.

### Maser core physics 8: PATCH VERDICT hunk 1 (g0 gains sqrt(sigma_2) = 1/sqrt2): accept, but only together with hunk 3 and not with hunk 2

- **Severity:** medium. **Kind:** physics-error. **Effort:** S. **Confidence:** high (0.9).
- **Files:** `scratch:twin-uncommitted.diff:112-120`, `twin:src/nv_maser/physics/cavity.py:107-109`

**Evidence.** Physics is correct: for a spin-1 |0> to |-1> transition driven by a linearly polarised field perpendicular to the NV axis the matrix element is 1/sqrt(2) (checked with explicit spin-1 matrices), and B_zpf = sqrt(mu0*hbar*omega/2V) is the rms vacuum field. No other module applies its own sigma_2 or sqrt(2) to g0 (grep), so there is no double count elsewhere. Every consumer reads cavity_props.single_spin_coupling_hz and follows automatically: maxwell_bloch.py:193 and :319, spectral_maxwell_bloch.py:228, superradiance.py:310, squeezing_dynamics.py:927, maser_gain_frequency.py:587. All cooperativities halve together. Applied alone, without hunk 3, the branch's (p0 - 1/C) power formula returns 0 W for the default config because C(gain_budget 0.5) drops to 1.28, below 1/p0 = 2.

**Proposed fix.** Apply this hunk with hunk 3 and with the Q_m correction from the previous finding. Also read gamma_e from NVConfig instead of the hard-coded 28.025e9 at cavity.py:108. Update docstrings in config.py:414-417 and cavity.py:11.

### Maser core physics 9: PATCH VERDICT hunk 3 (P_out uses 1 - 1/C instead of p0 - 1/C): accept; it fixes a real double count of pump efficiency

- **Severity:** medium. **Kind:** bug. **Effort:** S. **Confidence:** high (0.95).
- **Files:** `scratch:twin-uncommitted.diff:32-93`, `twin:src/nv_maser/physics/amplifier.py:351-356`, `twin:src/nv_maser/physics/maxwell_bloch.py:336-343`, `twin:src/nv_maser/physics/phase1_validator.py:36-42`

**Evidence.** On this branch N_eff already contains pump_efficiency, yet amplifier.py subtracts 1/C from p0. Default config: amplifier 9.29e-10 W (gain_budget 1) and 1.68e-10 W (0.5) against Maxwell-Bloch analytic and numeric 2.451e-9 W and 9.29e-10 W, i.e. 2.6x and 5.5x low. It also returns 0 W while masing=True whenever 1 < C < 1/p0: at Q_L=3000, C=1.541, masing=True, P_out = 0.0 W (-999 dBm) against 1.068e-9 W from Maxwell-Bloch. With hunk 3 and a consistent C the three routes agree: 1.8586e-9 W at gain_budget 1 and 3.367e-10 W at 0.5 (numeric 3.358e-10). With the full patch including hunk 2 they still disagree: 6.73e-10 W against 1.859e-9 W, and 0 W against 3.36e-10 W.

**Proposed fix.** Apply the hunk. Add a test that compute_output_power equals compute_steady_state_power to 1e-9 relative. Update ADR-014 section 3 and the phase1_validator docstring; with consistent constants the default milestone power is about -64.7 dBm at gain_budget 0.5.

### Maser core physics 10: PATCH VERDICT hunk 4 (detuning de-rating): formula is correct, but nothing calls it and nothing tests it

- **Severity:** medium. **Kind:** missing-feature. **Effort:** S. **Confidence:** high (0.9).
- **Files:** `scratch:twin-uncommitted.diff:123-187`, `twin:src/nv_maser/physics/environment.py:343-347`, `twin:src/nv_maser/physics/environment.py:447-451`, `twin:src/nv_maser/physics/maser_gain.py:97-116`

**Evidence.** A linear-stability eigenvalue check of the mean-field equations with spin-cavity detuning (scratch detune_check.py) reproduces threshold C = 1 + (2*Delta/(kappa_c+kappa_s))^2 for Delta from 0 to 2.8 MHz (1.0462 at 50 kHz, 2.0004 at 232.7 kHz, 145.84 at 2.8 MHz). This equals the patch's factor 1 + (detuning/((kappa+gamma)/2))^2 with full-width linewidths in Hz. After applying the patch no caller passes detuning_hz and no test references it (grep). The gap it would close is real: the environment never compares the cavity frequency with the mean NV frequency, although MaserMetrics already computes transition_freq_mean_ghz. A mean field offset of 11.36 uT, equal to the stated uniformity limit, detunes by 318 kHz and lowers C by 2.87x; 0.1 mT lowers it by 146x.

**Proposed fix.** Apply the hunk. Pass detuning_hz = mean NV frequency minus cavity frequency at both environment call sites and report it. Add three tests: zero detuning is the identity, detuning equal to the half-width halves C, and the result is symmetric in sign. Document that the Lorentzian form assumes a homogeneous line.

### Maser core physics 11: Saturation power is about 70 dB too low; the config's default probe power wipes out the gain

- **Severity:** medium. **Kind:** physics-error. **Effort:** M. **Confidence:** high (0.85).
- **Files:** `twin:src/nv_maser/physics/maser_gain_frequency.py:311-312`, `twin:src/nv_maser/physics/maser_gain_frequency.py:529-536`, `twin:src/nv_maser/config.py:400-408`

**Evidence.** n_crit = (linewidth/(2 g0))^2/N_eff = 0.42 photons, giving P_sat = -157.2 dBm, 35 dB below the thermal noise in the cavity bandwidth (-122 dBm). The package's own driven Maxwell-Bloch solver shows -0.017 dB compression at 8e5 photons (-99 dBm) and -1.19 dB at -79 dBm, for a case where the formula says -149 dBm. The textbook single-emitter value gamma_perp*gamma_par/(4 g0^2) is 1.3e9 photons; dividing by N_eff has no physical basis. With the config default probe of -120 dBm, compute_gain_curve falls from 13.98 dB to -0.011 dB. The config text calls -120 dBm '1 pW' (it is 1 fW) and attributes it to Wang, whose measurements used inputs of roughly -47 to -36 dBm.

**Proposed fix.** Use n_sat = gamma_perp*gamma_par/(4 g0^2) with gamma_par = pump rate + 1/T1, apply saturation as an inversion factor 1/(1 + n/n_sat) solved self-consistently with the intracavity photon number, and test against the Maxwell-Bloch compression curve. Correct the config description.

### Maser core physics 12: Gain-bandwidth check uses the cold-cavity linewidth and ignores the twin's own gain-narrowing law

- **Severity:** medium. **Kind:** inconsistency. **Effort:** S. **Confidence:** high (0.9).
- **Files:** `twin:src/nv_maser/physics/gain_bandwidth_match.py:142-163`, `twin:src/nv_maser/physics/gain_bandwidth_match.py:205-207`, `twin:src/nv_maser/physics/snr_calculator.py:353`, `twin:src/nv_maser/physics/amplifier.py:597-613`

**Evidence.** With the default Q of 30,000 the module reports a 'maser gain bandwidth' of 49.0 kHz, which covers the 20 kHz readout, so the check passes. amplifier.compute_maser_gain (beta=1) gives the amplifier's 3 dB bandwidth as f/(Q_m*sqrt(G)): 20.3 kHz at 3 dB gain, 11.8 kHz at 10 dB, 4.45 kHz at 20 dB and 1.50 kHz at 30 dB. With Q_L = 1e4 it is 20.1 kHz at 16 dB and 4.5 kHz at 30 dB. The SNR budget assumes a fixed 30 dB maser gain over a 10 to 20 kHz readout.

**Proposed fix.** Compute the bandwidth from compute_maser_gain at the operating gain and report the maximum gain that fits the readout band. Make the SNR budget take gain from config and check it against bandwidth. Revisit the ADR-020 conclusion.

### Maser core physics 13: Inversion supply is optimistic: recovery rate ignores the pump, pump saturation ignores cycles per polarisation, N_eff omits the hyperfine fraction, and T2* is held fixed with density

- **Severity:** medium. **Kind:** physics-error. **Effort:** M. **Confidence:** medium-high (0.75).
- **Files:** `twin:src/nv_maser/physics/maxwell_bloch.py:189-190`, `twin:src/nv_maser/physics/optical_pump.py:119-125`, `twin:src/nv_maser/physics/pulsed_pump.py:99-100`, `twin:src/nv_maser/physics/cavity.py:203-212`, `twin:src/nv_maser/config.py:326-336`, `twin:src/nv_maser/config.py:1060-1067`

**Evidence.** (a) Maxwell-Bloch restores inversion at 1/T1 while taking the pumped inversion from the saturation curve; pulsed_pump's own equation relaxes at pump rate + 1/T1. CW power is therefore flat in laser power: 3.15 nW at 1 W and 3.44 nW at 16 W, about 55 microwave photons per NV per second while 2,349 to 37,585 optical photons are absorbed per NV per second. (b) The saturation formula gives inversion 0.44 at a pump rate of 410 per second and T1 = 4.8 ms; Breeze 2018 measured about 0.11 N there and model it as w/(w + 14.4/T1) = 0.12, so the twin is 3.7x high. (c) Breeze counts one in twelve NVs as active (four axes times three 14N hyperfine lines). The twin uses orientation_fraction 0.25 only, although the 318 kHz line is far narrower than the roughly 2.2 MHz hyperfine spacing, so N_eff and C are 3x high. (d) Density sweeps keep T2* at 1 us while SpectralConfig quotes 8.65 MHz width at 10 ppm, 27x broader. With the sigma_2 fix the default C at perfect uniformity goes 5.14 to 2.57, and to 0.86 with the hyperfine fraction.

**Proposed fix.** Add hyperfine_fraction to NVConfig (1/3 for 14N, 1/2 for 15N, 1 if nuclear-polarised) and use it in N_eff. Model saturation as rate/(rate + n_cyc/T1) with n_cyc about 14 configurable, and pass an effective recovery rate rate/n_cyc + 1/T1 to Maxwell-Bloch. Add a linewidth-versus-density model for sweeps. Add tests against the Breeze figures.

### Maser core physics 14: Spectral Maxwell-Bloch: lineshape applied twice, t2_echo_us documented but never used, dipolar refill depends on step size

- **Severity:** medium. **Kind:** bug. **Effort:** M. **Confidence:** high (0.85) for the numerics, medium for intended physics.
- **Files:** `twin:src/nv_maser/physics/spectral.py:134-137`, `twin:src/nv_maser/physics/spectral_maxwell_bloch.py:224`, `twin:src/nv_maser/physics/spectral_maxwell_bloch.py:240-241`, `twin:src/nv_maser/physics/spectral_maxwell_bloch.py:270-278`, `twin:src/nv_maser/physics/spectral_maxwell_bloch.py:408-422`, `twin:src/nv_maser/physics/dipolar.py:64-71`, `twin:src/nv_maser/config.py:301-309`

**Evidence.** The bin weights already carry the lineshape and each bin's state is a per-spin inversion (the solver's energy bookkeeping requires this), yet the pumped inversion per bin is also scaled by the lineshape. The ensemble inversion is 0.7071 of the configured value and the inverted-density width is 6.0 MHz instead of 8.65 MHz. config.py says t2_echo_us is used by this solver to avoid double counting T2*; it is referenced nowhere, and the solver uses 2/T2* per packet on top of the explicit inhomogeneous distribution. The stretched-exponential refill is applied once per split interval: after one refill time the remaining deficit is 0.368 in 1 step, 0.042 in 10 steps (the solver's choice) and 4.5e-5 in 100 steps, so the dynamics are a plain exponential about 3x faster than configured and not the alpha = 0.5 law. n_bursts comes out 7, 4, 7, 7, 4, 5 for 51 to 1601 bins while peak photons converge (1.72e14; the 51-bin test grid is 11% high).

**Proposed fix.** Use a uniform pumped inversion per bin. Use t2_echo_us for the packet width, or delete the field. Implement the refill as a fixed sum of exponentials fitted to the stretched law, or track hole age per bin. Replace the median-based burst counter with prominence-based peak detection and add a grid-convergence test.

### Maser core physics 15: Signal-chain maser emission power breaks photon conservation and the coupling fraction

- **Severity:** medium. **Kind:** physics-error. **Effort:** S. **Confidence:** high (0.9).
- **Files:** `twin:src/nv_maser/physics/signal_chain.py:118-140`, `twin:src/nv_maser/physics/signal_chain.py:315-316`

**Evidence.** The model sets emission to hbar*omega times the homogeneous linewidth per pumped spin: 5.5e-5 W (-12.6 dBm) against 2.45e-9 W (-56.1 dBm) from Maxwell-Bloch, a 43.5 dB gap. That is 5.6e19 microwave photons per second while only 7.7e17 optical photons per second are absorbed at 2 W, i.e. 73 microwave photons per pump photon. The diamond volume here is 14.1 mm3, against 5.0 mm3 in the cavity model. Coupled power is emission times beta, so 200% of the emitted power leaves the port at beta = 2; the config documents beta/(1+beta). The reported snr_db values are built on this. This module may overlap another reviewer's area.

**Proposed fix.** Take the power from compute_steady_state_power or the Maxwell-Bloch result (zero below threshold), couple with beta/(1+beta), and use one source for the diamond volume. Add a test that microwave photons emitted never exceed pump photons absorbed.

### Maser core physics 16: PATCH VERDICT hunk 5 (nested_50mt magnet preset): harmless addition; field claim roughly met, depth and uniformity claims not, and it is unused and untested

- **Severity:** low. **Kind:** missing-test. **Effort:** S. **Confidence:** high (0.85).
- **Files:** `scratch:twin-uncommitted.diff:5-23`, `twin:src/nv_maser/physics/single_sided_magnet.py:370-427`, `twin:docs/RESULTS.md:125-126`

**Evidence.** Evaluated on a scratch copy: Bz on axis at 15 mm is 49.50 mT (1% under target). There is a flat region between a minimum at 12.32 mm (49.44 mT) and a maximum at 16.57 mm (49.53 mT), 1,664 ppm peak to peak over 12.5 to 17.5 mm. sweet_spot() reports 12.32 mm, not the 15 mm in the docstring and target_depth_mm. validate_sweet_spot_milestone gives b0_pass True but 18,434 ppm volumetric uniformity against the 500 ppm target, so milestone_pass is False. The magnet is 143 cm3 of NdFeB, about 1.07 kg, 88 mm across. Nothing references the preset. It is a barrel magnet with axial field, which RESULTS.md shows gives 0 uT/A useful coil field with the spiral coil (only the butterfly coil works). It breaks no tests.

**Proposed fix.** Keep it as an optional preset. Correct the docstring to say 49.5 mT at 15 mm with extrema at 12.3 and 16.6 mm. Add a regression test pinning those values. State that it needs the butterfly coil.

### Maser core physics 17: 'Validated against Wang 2024' values are back-fitted at the wrong frequency and medium; no tight literature benchmarks or cross-module invariant tests

- **Severity:** low. **Kind:** docs. **Effort:** S. **Confidence:** high (0.9).
- **Files:** `twin:src/nv_maser/physics/amplifier.py:429-431`, `twin:src/nv_maser/physics/amplifier.py:615-617`, `twin:src/nv_maser/physics/maser_gain_frequency.py:62-64`, `twin:tests/test_amplifier.py:693-698`, `twin:docs/adr/ADR-015-analytical-maser-gain-bandwidth.md:153-169`, `twin:src/nv_maser/physics/q_boost.py:46-49`, `twin:docs/adr/ADR-014-maser-amplifier-magnetic-q-noise-temperature.md:214`

**Evidence.** Q_L = 1337 and Q_m = 1589 at 2.87 GHz, described as a room-temperature NV maser, were solved backwards from 14.5 dB and 340 kHz (ADR-015), so the 'validation' is circular. The paper is a 9.4056 GHz pentacene device with Q0 = Q_e = 2.2e4 and Q_m about 1.3e4, as the repo's own research note records. With those real values the twin's gain and bandwidth formulas give 14.81 dB and 131.5 kHz, matching the paper's calculated 14.8 dB and 0.13 MHz (0.34 MHz is the measured bandwidth). So a genuine benchmark is available and passes. q_boost.py and ADR-014 cite two different titles, neither the paper's, and q_boost.py gives the wrong first-author initial. Several docstrings call the Wang device an NV maser.

**Proposed fix.** Replace the back-fitted constants by the real-parameter benchmark (Q_m 1.29e4 within 3%, 14.8 dB within 0.6 dB, 0.13 MHz). Add invariants: C == Q_L/Q_m; amplifier power == Maxwell-Bloch power; default Maxwell-Bloch run converged; linewidth below cavity linewidth when masing. Correct the citations.

### Maser core physics 18: Smaller verified defects in the maser core

- **Severity:** low. **Kind:** bug. **Effort:** S. **Confidence:** high (0.9).
- **Files:** `twin:src/nv_maser/physics/gain_lock.py:153-159`, `twin:src/nv_maser/physics/gain_lock.py:18`, `twin:src/nv_maser/physics/amplifier.py:404-419`, `twin:src/nv_maser/physics/maxwell_bloch.py:251-259`, `twin:src/nv_maser/physics/superradiance.py:12-18`

**Evidence.** 1) GainLockResult.lock_time_t1_units returns locked_at_us unchanged (1234.0 for 1234 us; expected 0.247 at T1 = 5 ms). 2) gain_lock.py:18 calls 1/(pi T2*) a half-width; it is the full width. Line 43 says T1 = 6 ms; the default is 5 ms. 3) The spin temperature uses a different inversion definition from Q_m: at pump_efficiency 0.5 the population difference is 0.25 there and 0.5 in Q_m. Below pump_efficiency 1/3 (inside the config's 'realistic 0.2-0.4') the spin temperature turns negative while Q_m still reports gain; with Q_L = 2e6 and a 4 K bath this yields T_a = -0.45 K and below_sql = True. 4) Maxwell-Bloch gain_db omits the promptly reflected wave: it reports +2.6 dB at C = 0.257 where the reflection gain is -9.2 dB, and 0 dB for an empty critically coupled cavity that absorbs everything. 5) superradiance.py's header says peak power scales as N^2 but the code computes hbar*omega*kappa*N/4.

**Proposed fix.** 1) Divide by T1, passed in or stored on the result. 2) Correct the two docstrings. 3) Derive both level populations from one inversion definition, p0 = (1+2*eta)/3 and p_lower = (1-eta)/3, and clamp or raise when not inverted. 4) Compute reflection gain as |1 - kappa_e*a/V|^2 or rename the field. 5) Fix the docstring.

### Capabilities the reviewer proposed

- NV level-structure and operating-point engine: full spin-1 Hamiltonian for all four orientations with 14N or 15N hyperfine structure and an arbitrary field vector, returning per-class transition frequencies, B1 matrix elements, and the sign and size of inversion from a multi-level optical-pumping rate model. Use it to map field versus cavity frequency for where gain exists (above 102.4 mT), to retarget the Halbach and cavity presets automatically (for example 154.9 mT with the existing 1.47 GHz cavity), and to back hard literature benchmarks (Breeze: 430 mT, 9.2 GHz, one in twelve NVs active, inversion about 0.11 N; Wang: Q_m 1.3e4, 14.8 dB, 0.13 MHz).
- One stochastic Maxwell-Bloch solver with thermal and spontaneous noise, pump-rate dynamics and spin-cavity detuning, with automatic convergence and stiff integration. From a single set of equations it would give threshold, turn-on, relaxation oscillations and limit cycles, CW power versus pump power, gain compression, linewidth and phase noise including thermal photons, and amplifier gain, bandwidth and noise temperature. It replaces the five closed-form models that currently disagree and makes cross-module invariants testable.
- Receiver-stage feasibility optimiser: from the solved cavity (cavity_geometry), coupling, NV parameters and a Q-boost model that includes feedback noise, compute the trade-off between gain, bandwidth, noise temperature and compression for the maser amplifier. Compare it with (a) a conventional 75 K LNA, (b) the parametric up-converter, and (c) a spin-refrigerator mode that the present 50 mT hardware could actually run, where the pumped NV ensemble cools the receive resonator (188 K and about 150 K demonstrated at room temperature). Include thermal detuning (cavity frequency drift, dD/dT, magnet temperature coefficient) and a frequency-lock loop, and output a quantitative go or no-go for the maser stage in the MRI SNR budget.

## MRI and signal chain (twin)

Read-only audit of the twin's MRI and receive-chain modules (about 30 files in twin:src/nv_maser/physics) plus the hardware docs that quote their numbers. Nothing in either repo was changed and the full test suite was not run; every finding below was checked with a small targeted snippet against advance/2026-12-28.

The published numbers in docs/RESULTS.md do reproduce from the code: Track 1 SNR 0.54 / 7.80 / 30.78 / 429.9, Track 3 FFT 13.74 dB and FISTA 20.17 dB, shield 61.2 dB, imaging table 0 / 0.66 / 3.55, direct readout 2.06 fT/rtHz, 132 K. Most of them do not survive a physics check. Four themes account for nearly all of it:
1. The maser is evaluated in a self-oscillating state while being used as a linear preamplifier; in its stable-amplifier regime the repo's own formula gives at least 300-600 K and a few kHz of bandwidth.
2. Slice thickness, static gradient, receiver bandwidth and sequence timing are set independently, so depth-profile and pre-polarised SNR figures are overstated and two milestone validators pass on a coil/magnet pair that has zero signal.
3. The 3D imaging study drops the off-resonance term through an unpacking slip and compares against a mis-registered FFT baseline.
4. The mu-metal shield saturates, and the stray field it is sized for is far below what the Marble magnet model produces.

Checked and found sound: equilibrium magnetisation and reciprocity EMF (peak signal over rms noise is the usual MRI convention), Friis cascade algebra, Penfield-Rafuse up-converter gain and noise, butterfly-coil elliptic integrals, Lorentzian rejection formula, FISTA step and MoDL data-consistency algebra, white-FM Allan derivation.

Repro snippets are temporary files outside both repos, for example scratch:chk_mri3d_b.py (off-resonance fix and re-run), scratch:chk_depth.py (depth-profile bandwidth) and scratch:chk_stray.py (shield and stray field).

| # | Severity | Kind | Finding |
|---|---|---|---|
| 1 | critical | physics-error | Maser is modelled outside its stable-amplifier regime: noise temperature, gain bandwidth and gain-lock set-point contradict each other |
| 2 | high | bug | 3D MRI forward model never applies the B0 off-resonance term (meshgrid outputs unpacked in the wrong order) |
| 3 | high | bug | Naive-FFT baseline is mis-registered and the reconstruction study reuses one operator for data and inversion, so 'FISTA/MoDL beats FFT' is not evidence |
| 4 | high | physics-error | Depth-profile and SNR models set slice thickness, static gradient and receiver bandwidth independently; Phase-4/9 milestones close on that basis and on a coil/magnet pair with zero signal |
| 5 | high | physics-error | Mu-metal shield model ignores saturation and is fed a stray field far below the Marble magnet's; the 61.2 dB figure quoted in four hardware documents is not achievable |
| 6 | high | physics-error | Headline Track-1 SNR rows: CPMG saturation uses the full TR, pre-polarisation time is missing from scan time, and the 0.35 T pulse has no feasibility model |
| 7 | high | physics-error | signal_chain budget: ADC noise neither input-referred nor bandwidth-scaled, emission power 2e4 times the Maxwell-Bloch result, coupling beta used as a multiplier |
| 8 | medium | bug | SNR budget ignores maser and LNA noise in the passive-mixer chain; the Friis system temperature it computes is never used |
| 9 | medium | physics-error | Quantum-noise model omits the thermal photons of the 300 K cavity (about 4,250 against n_sp = 1.5) |
| 10 | medium | physics-error | RF-interference and IMD3 models ignore the mixer's frequency translation: co-channel Larmor-band interference is reported as 95 dB rejected |
| 11 | medium | bug | Gridding reconstruction shades the image towards the centre (normalised Gaussian kernel, no de-apodisation); Phase-6 and R8 validators cannot see it |
| 12 | medium | physics-error | Surface-coil body noise lacks N-squared scaling, so cryogenic and superconducting SNR rows are overstated by at least 2x; coil Q and bandwidth never enter |
| 13 | medium | bug | Pulse-simulation adapters: Bloch profile frequency axis is off by N/2pi, and the 'EPG' CPMG never applies the dephasing operator, so the refocusing angle has no effect |
| 14 | medium | physics-error | Coil-free NV readout floor assumes 10 uW of maser output and no cavity pulling |
| 15 | low | physics-error | 'Golay figure-8' gradient efficiency is the coaxial Maxwell-pair formula and has no depth dependence |
| 16 | low | bug | Smaller correctness bugs in MRI utilities |

### MRI and signal chain 1: Maser is modelled outside its stable-amplifier regime: noise temperature, gain bandwidth and gain-lock set-point contradict each other

- **Severity:** critical. **Kind:** physics-error. **Effort:** M. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/signal_chain.py`, `twin:src/nv_maser/physics/amplifier.py`, `twin:src/nv_maser/physics/snr_calculator.py`, `twin:src/nv_maser/physics/gain_bandwidth_match.py`, `twin:src/nv_maser/physics/gain_lock.py`, `twin:docs/RESULTS.md`, `hardware:docs/SUBSYSTEMS.md`

**Evidence.** The repo's own Wang Eq. 4 (signal_chain.py:207-241, amplifier.py:242-284) is T_a = Q_m/(Q0-Q_m)*T_bath, and a stable amplifier needs Q_m > Q_L, so T_a > T_bath/beta with beta = Q0/Q_L - 1. Evaluated with the repo function: default MaserConfig (Q_L 10,000, beta 1) gives at least 300 K (367 K at 20 dB gain); the TiO2 and SrTiO3 pucks in RESULTS.md (6,947/4,632 and 3,175/2,117, beta 0.5) give at least 600 K (825 K at 20 dB). The 132 K in RESULTS.md:93 is computed at Q_m = 6,107 < Q_L with cooperativity 1.09, i.e. a self-oscillating maser. snr_calculator.py:348 assumes 5 K and :353 hard-codes 30 dB gain. gain_bandwidth_match.py:142-163 uses the cold-cavity width f0/Q_L = 49 kHz and passes risk R2 against a 20 kHz readout, but the repo's compute_gain_curve gives a 3 dB bandwidth of 1.50 kHz at 30 dB, 4.45 kHz at 20 dB and 11.8 kHz at 10 dB (Q_L 30,000; 4.5 / 13.4 / 35 kHz for Q_L 10,000). GainLockConfig.target_cooperativity = 1.10 (gain_lock.py:95) holds the device in oscillation, where it cannot linearly amplify the up-converted NMR signal; hardware docs/SUBSYSTEMS.md:114 also plans an LO locked to the maser carrier. Docstrings label Q_m >= Q0 as at or above oscillation threshold (it is the no-net-gain side) and snr_calculator.py:344-345 then sets T_maser = 0 K there.

**Proposed fix.** Add one operating-point function that returns regime (absorber / amplifier / oscillator), reflection gain, 3 dB bandwidth, T_a and saturation power from (Q_m, Q_L, beta, T_bath), and make snr_calculator, gain_bandwidth_match, rf_rejection, gain_lock and FieldEnvironment consume it. Refuse to report an amplifier noise temperature when Q_m <= Q_L. Lock the gain below threshold on a measurable observable. Then sweep coupling beta, NV density and Q-boost: low noise needs Q_m much smaller than Q0 with strong over-coupling (Q_m = Q0/20 with beta > 19 gives about 16 K and MHz-scale bandwidth), the opposite of the beta = 0.5 cavities now drawn. Update RESULTS.md and the hardware coupling-port design to match. Add a regression test that gain, bandwidth and T_a come from one consistent state.

### MRI and signal chain 2: 3D MRI forward model never applies the B0 off-resonance term (meshgrid outputs unpacked in the wrong order)

- **Severity:** high. **Kind:** bug. **Effort:** S for the fix and tests, M to re-baseline the study. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/mri_forward_3d.py`, `twin:tests/test_mri_3d.py`, `twin:docs/RESULTS.md`, `twin:docs/adr/ADR-034-breakthrough-quantum-matched-mri-and-superradiant-twin.md`

**Evidence.** mri_forward_3d.py:374 reads `_, t_ro_grid = np.meshgrid(t_ro_axis, np.zeros(nk))`, which keeps the all-zero second output, so t_ro_flat is identically 0 and the phase term at :394 vanishes. Check: build_physics_encoding_matrix with include_off_resonance True and False gives max|dE| = 0.0. RESULTS.md:159 says the model includes the Marble field (371.5 kHz peak to peak over 24 mm) and reports FFT 13.74 dB / FISTA 20.17 dB; I reproduce exactly those values with the term absent. With the unpacking corrected and the same noise level: FFT 7.90 dB, FISTA with perfect field knowledge 17.95 dB, and off-resonant data reconstructed with a model that lacks the term 7.28 dB. The readout accumulates up to 12 cycles of off-resonance phase, i.e. pixel shifts of -2.9 to +19.4 mm in a 24 mm field of view. Separately, the assumed k-space grid (2.5 us dwell, dk = 1/24 mm) implies a 0.39 T/m readout gradient, which is 296 A in the modelled Gx coil (1.32 mT/m/A); hardware docs/SUBSYSTEMS.md:122-123 plans about 5 A (7 mT/m). No test exercises include_off_resonance.

**Proposed fix.** Use `t_ro_grid, _ = np.meshgrid(t_ro_axis, np.zeros(nk))` (or np.tile along the readout axis). Add tests that include_off_resonance changes E and that reconstructing off-resonant data with a field-free model degrades PSNR. Derive the dwell time from the gradient the coil and driver can deliver and assert the required current is within limits. Re-run Track 3 and update RESULTS.md and ADR-034.

### MRI and signal chain 3: Naive-FFT baseline is mis-registered and the reconstruction study reuses one operator for data and inversion, so 'FISTA/MoDL beats FFT' is not evidence

- **Severity:** high. **Kind:** bug. **Effort:** M. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/mri_recon_3d.py`, `twin:src/nv_maser/physics/mri_forward_3d.py`, `twin:tests/test_mri_3d.py`

**Evidence.** Pixel centres sit at (i + 0.5 - n/2)*dx (mri_forward_3d.py:131, :344) while reconstruct_naive_fft (mri_recon_3d.py:107-132) assumes integer centres and returns an nk x nk image (pitch FOV/nk = 0.8 mm) that is centre-cropped onto the n x n truth grid (1.0 mm). With ideal physics and no noise (off-resonance, gradient non-linearity and B1 shading all disabled) it scores PSNR 6.5-6.7 dB and SSIM about 0 for n/nk = 24/30 and 32/40, and 12.3 dB for nk = n. Undoing the half-pixel phase ramp and cropping k-space to n x n gives 120 dB and SSIM 1.000 on the same data. The only assertions are `m_fis.psnr_db > m_fft.psnr_db` (tests/test_mri_3d.py:57) and `m_mod.ssim > m_fft.ssim` (:86), which this baseline guarantees. In addition the same matrix E on the same grid generates and inverts the data (mri_forward_3d.py:420-422), so there is no intravoxel dephasing and no field-map error; MoDL is trained and tested on one phantom family in which only the lesion moves (mri_recon_3d.py:355-357). E is badly conditioned (cond about 1.7e8; 153 of 576 singular values below 10% of the largest). MRI3DConfig.slice_thickness_mm is never used, so noise is calibrated for a 1 mm cube.

**Proposed fix.** Make the FFT baseline registration-correct (compensate the half-pixel offset, resample to the truth grid) and add a test that ideal data reconstructs above 40 dB. Generate data on a grid at least 3x finer than the reconstruction grid with intravoxel integration, reconstruct with a perturbed field map (for example 1% B0 error and 0.5 mm shift), and hold out phantom families for MoDL. Report corrected FFT, conjugate-phase, exact-model and mismatched-model results side by side, plus the singular-value spectrum of E. Use the slice thickness in the voxel volume.

### MRI and signal chain 4: Depth-profile and SNR models set slice thickness, static gradient and receiver bandwidth independently; Phase-4/9 milestones close on that basis and on a coil/magnet pair with zero signal

- **Severity:** high. **Kind:** physics-error. **Effort:** M. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/depth_profile.py`, `twin:src/nv_maser/physics/phase4_validator.py`, `twin:src/nv_maser/physics/phase9_validator.py`, `twin:src/nv_maser/physics/probe.py`, `twin:src/nv_maser/physics/depth_limit_calculator.py`, `twin:src/nv_maser/config.py`

**Evidence.** simulate_depth_profile takes signal from a slab depth_resolution_mm thick (depth_profile.py:194-196) but noise in the fixed readout_bandwidth_hz of 10 kHz (:265-271). For the default barrel magnet the on-axis gradient is 1.2-74 T/m, so a 0.5 mm bin spans 26 kHz to 1.57 MHz (217 kHz at the fat bin, 232 kHz at 10 mm muscle) and a 10 kHz band excites only about 22 um of it. The 0-30 mm profile spans 6.2 MHz against a coil bandwidth near 25 kHz, and B0(z) is non-monotonic, so two depths share a frequency. Validators report Phase 4 max SNR 20.75 and Phase 9 fat 20.3 / muscle 3.30 in 102.4 s, both closed. Matching the noise bandwidth to the bin lowers SNR by 4.7x (muscle 3.30 becomes 0.68, below the threshold of 3); keeping 10 kHz lowers it by about 22x; and 102 s covers one of several hundred frequency steps. compute_probe_performance has the same split (its default report prints a 0.066 mm depth resolution next to an SNR for a 3 mm voxel), as does the R7 depth-limit sweep (a 3 mm voxel at 10 mm spans 1.39 MHz). For the Marble rows in RESULTS.md the 2 mm bin at 9 mm spans 86 kHz, so SNR 3.55 is overstated by 2.9-8.6x. All these defaults use barrel magnet + spiral coil with use_vector_reciprocity=False; the same profile with True returns SNR 0.0, which RESULTS.md:125 itself lists. The default barrel also has its sweet spot at 5.18 mm and 147 mT (not 50 mT at 20 mm as the validator docstrings say), and validate_sweet_spot_milestone() on defaults returns False.

**Proposed fix.** Derive the excited slice from bandwidth and local gradient, dz = BW/(gamma*|dB0/dz|), capped at the requested bin, or set the noise bandwidth to gamma*|G|*dz; cap bandwidth by the coil's f0/Q; count frequency steps in the scan time; flag depths that share a Larmor frequency. Make vector reciprocity the default, default to a magnet/coil pair that has signal, and pass the flag through snr_vs_depth and compute_depth_limit. Tests: SNR per unit depth invariant under bin refinement at fixed bandwidth; zero SNR when B1 is parallel to B0.

### MRI and signal chain 5: Mu-metal shield model ignores saturation and is fed a stray field far below the Marble magnet's; the 61.2 dB figure quoted in four hardware documents is not achievable

- **Severity:** high. **Kind:** physics-error. **Effort:** M. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/shielding.py`, `twin:scripts/real_3d_shimming_study.py`, `twin:src/nv_maser/physics/disturbance.py`, `twin:src/nv_maser/physics/probe.py`, `twin:docs/RESULTS.md`, `hardware:docs/SUBSYSTEMS.md`, `hardware:assembly/phase1-maser-assembly.md`, `hardware:cad/probe-housing/README.md`, `hardware:docs/plans/phase0-1-build-plan.md`

**Evidence.** scripts/real_3d_shimming_study.py:141 calls compute_shielding(0.030, MuMetalShellConfig(inner_radius_mm=27, thickness_mm=1)) and gets S = 1149, 61.2 dB, 26 uT, with constant mu_r = 50,000 (shielding.py:141-163). A thin high-permeability sphere must carry 3*B0*pi*r^2 of flux through 2*pi*r*t of wall, so B_wall = 1.5*B0*r/t = 1.24 T, above mu-metal saturation (about 0.75-0.8 T); the wall stays under 0.6 T only for an external field below 14.5 mT. The incident field is also understated. magpylib on the repo's own Marble magnet (947 g, all three blocks polarised +x, 146 A m2) gives 323 mT at 50 mm along x (the script's stated geometry, where the 54 mm can would overlap the block whose edge is at 38.8 mm), 65 mT at 50 mm along y and 35 mT at 100 mm: wall flux densities of 1.4-13 T. ImagingMagnetDisturbanceConfig defaults to a 150 g z-oriented dipole (20.7 A m2). probe.compute_stray_field_rms ignores magnet_type (56.6 mT for barrel and Marble alike) and ring polarity (summed volume 5.9e-5 m3 against a net 1.05e-5 m3). The multilayer product (shielding.py:216-254) omits the 1-(R1/R2)^3 coupling factor: the default two-layer case reads 129.0 dB against 125.0 dB, and the docstring calls the product conservative. The hardware repo repeats 61.2 dB at docs/SUBSYSTEMS.md:68, assembly/phase1-maser-assembly.md:32-33, cad/probe-housing/README.md:7 and docs/plans/phase0-1-build-plan.md:37-39.

**Proposed fix.** Add a wall flux-density check with a B-H curve (mu_r(B) and saturation) and return a saturated flag and effective shielding factor. Compute the incident field and its gradient from the actual magnet model at the actual maser position with magpylib instead of a hard-coded 30 mT. Use the coupled-shell formula for multiple layers. Then size a two-stage shield (outer high-saturation steel, inner mu-metal) or move the maser, and mark the hardware figures as unverified until that is done. Tests: reported attenuation drops once B_wall exceeds saturation.

### MRI and signal chain 6: Headline Track-1 SNR rows: CPMG saturation uses the full TR, pre-polarisation time is missing from scan time, and the 0.35 T pulse has no feasibility model

- **Severity:** high. **Kind:** physics-error. **Effort:** S for timing, M for the coil model. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/pulse_sequence.py`, `twin:src/nv_maser/physics/snr_calculator.py`, `twin:src/nv_maser/physics/depth_profile.py`, `twin:docs/RESULTS.md`, `hardware:docs/SUBSYSTEMS.md`

**Evidence.** simulate_cpmg uses sat = 1 - exp(-TR/T1) (pulse_sequence.py:290-291; same in depth_profile.py:217-233), although longitudinal magnetisation only recovers after the last refocusing pulse. For the published case (64 echoes at 1 ms, TR 100 ms, T1 600 ms) recovery lasts 36 ms: 0.058 instead of 0.154, a 2.64x overstatement (7.80 becomes 2.96; 108.9 becomes 41). There is no check that the train fits in TR: n_echoes = 2000 (2 s) with TR = 100 ms is accepted. With prepolarization_tesla set, the 500 ms build-up factor and the TR = 100 ms saturation factor are both applied (snr_calculator.py:268-276, :302-314) and scan_time_s = n_averages*TR (:412), so 25.6 s is reported for 256 shots that each contain a 500 ms pulse (at least 144 s). mri_forward_3d.py:464 does add the 500 ms, so the two modules disagree. A 0.35 T field at 15 mm depth from a single-sided coil needs at least 21,700 ampere-turns (best loop radius 21 mm), a multi-kW load, and nothing models it; RESULTS.md:147 qualifies only the 77 K row and hardware docs/SUBSYSTEMS.md:121 reserves 'space for a coil'.

**Proposed fix.** Use sat = 1 - exp(-(TR - t_last_refocus)/T1) and validate te_first + (N-1)*ESP < TR. When pre-polarising, drop the TR saturation factor, define the repetition as pre-pol + ramp + echo train, and report that as scan time in both modules. Add a pre-polarisation coil model (ampere-turns, resistance, I2R, temperature rise, ramp-down time against T1) and make the SNR rows conditional on it. Regenerate the RESULTS.md table.

### MRI and signal chain 7: signal_chain budget: ADC noise neither input-referred nor bandwidth-scaled, emission power 2e4 times the Maxwell-Bloch result, coupling beta used as a multiplier

- **Severity:** high. **Kind:** physics-error. **Effort:** M. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/signal_chain.py`, `twin:src/nv_maser/physics/sensitivity.py`, `twin:docs/RESULTS.md`

**Evidence.** With defaults, P_quant = P_FS/(1.5*4^bits) = 2.5e-13 W (signal_chain.py:184-204) is added to thermal and amplifier terms of 5e-18 W in 1 kHz (:324-330): it is 4.8e4 times larger and gives T_sys = 1.8e7 K. lna_gain_db is never read. Referred to the LNA input and scaled by BW/(fs/2) the ADC term is 0.4-4 K. compute_maser_emission_power (:92-140, hbar*omega*Gamma_h*N*eta) gives 55 uW (-12.6 dBm), which is 10.5 times the photon-number bound of a fully absorbed 2 W pump (5.2 uW) and 2.2e4 times compute_steady_state_power (2.45 nW). Line 316 multiplies by coupling_beta, so beta = 2 extracts 200% (the config text says beta/(1+beta)). The 78.6 dB in RESULTS.md:93 survives only because a 2.7e4 signal error and a 4.8e4 noise error cancel. The Friis 'gain' is P_out/(k*T_maser*B) (:337-350) and quantum_advantage_db evaluates to 82.3 dB where ADR-010 says about 35 dB. Maser output power differs by five to six orders across the code base: 55 uW here, 10 uW default in direct_nv_readout.py:57, 2.45 nW and 15 nW from Maxwell-Bloch, -69.5 dBm in the hardware build plan.

**Proposed fix.** Refer ADC noise to the input: P_FS/(1.5*4^bits) * (2B/fs) / G_chain, with fs and stage gains in SignalChainConfig. Take signal power from the Maxwell-Bloch or amplifier result as the single source of truth and assert it against the pump-photon bound. Use beta/(1+beta). Pass maser gain explicitly. Regression test: budget power equals Maxwell-Bloch power times beta/(1+beta) times insertion loss.

### MRI and signal chain 8: SNR budget ignores maser and LNA noise in the passive-mixer chain; the Friis system temperature it computes is never used

- **Severity:** medium. **Kind:** bug. **Effort:** S. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/snr_calculator.py`, `twin:src/nv_maser/physics/up_conversion.py`

**Evidence.** snr_calculator.py:369-381 sets noise_total_v = sqrt(noise_coil^2 + 4kT_mixer*R*BW). There is no T_maser/G_mixer or T_LNA/(G_mixer*G_maser) term, while t_sys from friis_system_temperature_with_mixer (:372-378) is only reported. Run at 15 mm: SNR per shot is 0.0340 for T_maser of 5 K, 132 K and 5,700 K alike, while the reported T_sys goes from 1,862 K to 27,301 K. The parametric branch (:356-367) includes the maser term but not the LNA. For Q_m >= Q0 the infinite noise temperature is replaced by 0 K (:344-345), which gives the best maser_advantage_db (0.97 dB) where the maser has no gain. maser_advantage_db also leaves out the up-converter the maser cannot work without. The depth-profile path uses coil noise only.

**Proposed fix.** Set noise_total^2 = noise_coil^2 + 4k(T_sys - T_coil)*R*BW with T_sys from the Friis function in both branches; propagate infinity (SNR 0) instead of substituting 0 K; redefine or drop maser_advantage_db in favour of the full-chain ratio; use the same receiver noise in simulate_depth_profile. Test: SNR strictly decreases as T_maser rises.

### MRI and signal chain 9: Quantum-noise model omits the thermal photons of the 300 K cavity (about 4,250 against n_sp = 1.5)

- **Severity:** medium. **Kind:** physics-error. **Effort:** S. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/quantum_noise.py`, `twin:src/nv_maser/physics/stability.py`, `twin:src/nv_maser/physics/sensitivity.py`, `twin:src/nv_maser/physics/signal_chain.py`

**Evidence.** quantum_noise.py:224-260 and :289-318 use n_sp alone: linewidth = (kappa/2pi)*n_sp/(2N) and T_noise = hbar*omega*n_sp/k = 0.106 K. At 1.47 GHz and 300 K the mode holds n_th = 4,252 thermal photons, and every loss channel at bath temperature injects them (the same physics as Wang Eq. 4 in signal_chain.py, which gives 132 K or more). Including them multiplies the linewidth by 2,836 (default run: 2.0e-5 Hz becomes 0.057 Hz), so the Schawlow-Townes sensitivity and every Allan-deviation curve in stability.py are 53 times too optimistic and phase noise is 34.5 dB too low. Knock-on effects: compute_friis_system_temperature returns 0.106 K, and the default run reports a Friis floor of 1.1 fT/rtHz below the 'fundamental' Schawlow-Townes floor of 64 fT/rtHz. Smaller convention slips in sensitivity.py: fields documented as one-sided spectral densities use the 1 s Allan convention (a factor sqrt 2), and allan_deviation_1s_t is documented as eta/sqrt(2pi) but returns eta.

**Proposed fix.** Use n_sp + n_th weighted by the loss channels (or equivalently T_a from Eq. 4) in the linewidth, phase noise and Allan functions, keep the quantum-limited figure as a separately labelled field, and fix the spectral-density convention. Tests: the 300 K result is at least the Eq. 4 value and tends to the n_sp limit as temperature goes to zero.

### MRI and signal chain 10: RF-interference and IMD3 models ignore the mixer's frequency translation: co-channel Larmor-band interference is reported as 95 dB rejected

- **Severity:** medium. **Kind:** physics-error. **Effort:** M. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/rf_rejection.py`, `twin:src/nv_maser/physics/mixer_nonlinearity.py`

**Evidence.** rf_rejection.py:341-349 compares each interferer's own radio frequency with the maser centre. An interferer at 2.129 MHz, the NMR frequency, which the coil and body pick up and the up-converter places exactly at 1.4699 GHz, returns attenuation 95.5 dB and in_readout_band False. The default interferer list (:87-97) holds only 98 MHz to 5 GHz sources, which a 2 MHz tuned coil barely couples to, and omits both the MHz band (AM and short-wave broadcast, switch-mode supplies, electrosurgery) and the cellular L-band around 1.452-1.496 GHz that covers the maser frequency (a 1.470 GHz carrier gets only 12.5 dB). In mixer_nonlinearity.py:338-352 a pair with 2*f1 - f2 = 2.129 MHz (1.500 and 0.871 MHz) is not flagged, although that product is up-converted into the maser band. Risks R6 and R9 are closed on these outputs.

**Proposed fix.** Model the actual path: coil and matching transfer function, up-conversion (f to f_LO +/- f, image, RF-to-IF feed-through), maser passband, down-conversion. Evaluate interferers in the coil band and at the maser, image and LO-leak frequencies, and IMD3 products that land on the Larmor frequency. Add a body-antenna interference level and an optional reference-coil cancellation stage. Test: a 2.129 MHz tone gets 0 dB rejection.

### MRI and signal chain 11: Gridding reconstruction shades the image towards the centre (normalised Gaussian kernel, no de-apodisation); Phase-6 and R8 validators cannot see it

- **Severity:** medium. **Kind:** bug. **Effort:** M. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/reconstruction.py`, `twin:src/nv_maser/physics/phase6_validator.py`, `twin:src/nv_maser/physics/artifact_characterizer.py`

**Evidence.** grid_kspace (reconstruction.py:288-308) forms a weight-normalised Gaussian average with sigma = kernel_width = 3 cells, which smooths k-space, and nothing divides the image by the kernel's transform. A uniform phantom through the Phase-6 pipeline (64 x 64, 64 mm field of view) comes out at 0.77 of peak 4 pixels from centre, 0.27 at 8 pixels and 0.10 at 12 pixels. Exact Cartesian samples passed through grid_kspace alone give 0.26 at 8 pixels. In the 3 mm bar phantom the outer bars reconstruct at about 2% of the central bar (0.020 against 0.89). validate_phase6_milestone() still returns closed (PSF 1.79 mm, Michelson 0.32, SNR 65 dB) because the PSF is measured only at the centre (phase6_validator.py:317-346), contrast is a global mean dominated by the centre (:349-393), and 'SNR' is peak over the spread of the darkest quartile of a noise-free image (reconstruction.py:670-689). Density compensation is also off: np.histogram2d(ix, iy, bins=[nx, ny]) (:279) bins over the data range but is indexed by grid cell; for samples confined to the central half of k-space a sample at cell 20.4 is looked up in a bin covering 26.0-26.5.

**Proposed fix.** Use the sigpy NUFFT adjoint (already a dependency) or Kaiser-Bessel gridding with 2x oversampling, de-apodisation and a proper density-compensation function; pass range=[[0,nx],[0,ny]] to the histogram. Make the validator measure per-bar contrast across the field of view, flat-phantom uniformity above 0.9, off-centre PSFs, and inject noise at the SNR-budget level.

### MRI and signal chain 12: Surface-coil body noise lacks N-squared scaling, so cryogenic and superconducting SNR rows are overstated by at least 2x; coil Q and bandwidth never enter

- **Severity:** medium. **Kind:** physics-error. **Effort:** S. **Confidence:** high for the N-squared term, medium for the 1/3 coefficient.
- **Files:** `twin:src/nv_maser/physics/surface_coil.py`, `twin:src/nv_maser/config.py`, `twin:docs/RESULTS.md`

**Evidence.** surface_coil.py:285 sets R_body = omega^2*mu0^2*sigma*a^3/5 with no n_turns^2 (induced EMF scales with N, dissipation with N^2); body temperature is hard-coded to 310 K. For the default 5-turn coil at 1.92 MHz the code gives 0.078 mOhm; with N^2 it is 1.94 mOhm (about 3.2 mOhm with the 1/3 coefficient usually quoted for a loop on a conducting half-space). That is negligible for 300 K copper (0.107 Ohm, +1%) but dominant for the superconducting coil model (1.8 mOhm at 77 K): total noise rises from 3.03e-10 V to 6.41e-10 V, so the RESULTS.md rows built on it (108.9 and 429.9) are overstated by 2.1x (2.6x with 1/3), before any cryostat lift-off, which is not modelled. SurfaceCoilConfig.q_factor is unused: the superconducting coil's unloaded Q of about 5,400 means a 360 Hz bandwidth and a 0.9 ms ring-down time constant against a 10 kHz readout and 1 ms echo spacing. Two further formula slips: the 'Wheeler' inductance (:234) is a single-loop formula with an extra 1/2 and diameter in place of radius (0.82 uH against 1.97 uH), and sensitivity_off_axis (:180) has the wrong sign for depths under half the radius (0.35 against an exact 1.44 at 2 mm depth, 10 mm off axis).

**Proposed fix.** Use R_body = c*sigma*mu0^2*omega^2*N^2*a^3 with c about 1/3 and a lift-off factor, take body temperature from the config, add a lift-off parameter for cooled coils, report loaded Q, bandwidth and ring-down and warn when coil bandwidth is below readout bandwidth or dead time exceeds the echo time. Replace the off-axis approximation with the elliptic-integral loop field already used for the butterfly coil.

### MRI and signal chain 13: Pulse-simulation adapters: Bloch profile frequency axis is off by N/2pi, and the 'EPG' CPMG never applies the dephasing operator, so the refocusing angle has no effect

- **Severity:** medium. **Kind:** bug. **Effort:** S. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/sigpy_adapter.py`, `twin:src/nv_maser/physics/epg_adapter.py`, `twin:src/nv_maser/physics/t1t2_estimator.py`

**Evidence.** sigpy_adapter.py:453-456 passes x = 2*pi*df*dt to sigpy.mri.rf.abrm, which expects cycles over the whole pulse (df*dt*N). A 4 kHz, 1 ms, 256-point SLR pulse shows a 168.8 kHz half-maximum width in bloch_simulate_pulse against 4.0 kHz from a direct Bloch rotation (ratio 42, about N/2pi). In epg_adapter.py the shift operator _epg_grad (:155-180) is never called (:216-242, :278-303), so only the k = 0 state is ever populated. epg_cpmg returns exp(-t/T2) for refocusing angles from 60 to 180 degrees (first echo 0.9048 in every case), whereas EPG with dephasing gives first echoes of 0.844 / 0.679 / 0.452 / 0.226 at 150 / 120 / 90 / 60 degrees (Hennig's sin^2(alpha/2) law) and the usual odd-even oscillation. n_states and refocus_angle_deg (also exposed by t1t2_estimator.map_t2_from_cpmg) are therefore inert and the 'EPG versus analytical' cross-check is circular. In this probe the static gradient and the surface coil's B1 spread make these effects first-order; diffusion in the static gradient is also absent (at 10 T/m and 1 ms echo spacing the free-water decay rate is about 1.4e3 per second).

**Proposed fix.** Pass df*dt*len(pulse) to abrm. Apply the shift operator before and after each refocusing pulse, add a flip-angle distribution across the slice and an optional per-echo diffusion factor. Tests: designed pulse bandwidth recovered within 10%; first-echo amplitude follows sin^2(alpha/2).

### MRI and signal chain 14: Coil-free NV readout floor assumes 10 uW of maser output and no cavity pulling

- **Severity:** medium. **Kind:** physics-error. **Effort:** S. **Confidence:** medium.
- **Files:** `twin:src/nv_maser/physics/direct_nv_readout.py`, `twin:docs/RESULTS.md`

**Evidence.** direct_nv_readout.py:57 defaults maser_output_power_w to 1e-5 W, against 2.45 nW (default) and 15 nW (TiO2, 10 ppm) from the repo's Maxwell-Bloch model and above the 5.2 uW pump-photon bound. The published 2.06 fT/rtHz (reproduced) becomes 39 fT/rtHz at 15 nW and 96 fT/rtHz at 2.45 nW. The discriminator at :150-156 uses a frequency shift of gamma_e*dB, but an oscillator's frequency is pulled between cavity and spin line: d(f_osc)/d(f_spin) = cavity width/(cavity width + spin width) = 0.38 without Q-boost and 0.030 with the 20x boost (9.8 kHz cavity against a 318 kHz spin line). The boost credited with a 20x gain therefore gives about 1.5x; with pulling the thermal term alone is about 51 fT/rtHz at 10 uW and 1.3 pT/rtHz at 15 nW, which would move or remove the 448 kHz crossover in RESULTS.md:178. The thermal-photon omission above also applies to the Schawlow-Townes term. This module borders the maser-physics area and may be covered there too.

**Proposed fix.** Take output power and both Q values from the maser model, include the pulling factor and the maser's frequency-modulation response bandwidth, then recompute the crossover sweep. Test: the floor stops improving once the cavity is narrower than the spin line.

### MRI and signal chain 15: 'Golay figure-8' gradient efficiency is the coaxial Maxwell-pair formula and has no depth dependence

- **Severity:** low. **Kind:** physics-error. **Effort:** S. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/planar_gradient.py`, `twin:src/nv_maser/physics/probe.py`

**Evidence.** planar_gradient.py:233-257 uses eta = mu0*N*3*a^2*d/(a^2+d^2)^(5/2) = 12.09 mT/m/A for the default spec. magpylib gives exactly 12.093 for dBz/dz at the centre of a coaxial anti-Helmholtz pair, which is what the formula describes. The co-planar counter-wound pair the module claims to model gives dBz/dx of -62 (in the coil plane), -1.5 (5 mm), +11.0 (10 mm), +7.6 (15 mm) and +4.65 mT/m/A (20 mm): 2.6 times lower than the formula at the default 20 mm target, with a sign reversal near 5 mm. The value feeds build_phase_encode_scheme and compute_probe_performance. The docstring's '0.63 mu0 N/R^2' should be 2.12, and dBz/dx is the wrong field component for the Marble magnet, whose B0 lies along x.

**Proposed fix.** Evaluate efficiency by Biot-Savart at the imaging depth for the component parallel to B0 (the coil builders in mri_forward_3d.py can be reused), make depth an argument, and test against magpylib.

### MRI and signal chain 16: Smaller correctness bugs in MRI utilities

- **Severity:** low. **Kind:** bug. **Effort:** S. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/reconstruction.py`, `twin:src/nv_maser/physics/gain_lock.py`, `twin:src/nv_maser/physics/pulse_sequence.py`, `twin:src/nv_maser/physics/susceptibility_adapter.py`

**Evidence.** (a) reconstruct_depth_profile estimates T2* from the signal after exponential apodisation (reconstruction.py:616-640): a true 10 ms reads 1.46 ms and 2 ms reads 0.92 ms with the default settings; without apodisation both are exact. (b) GainLockResult.lock_time_t1_units (gain_lock.py:153-159) returns microseconds, not multiples of T1. The control law adds the PI output to the previous power every step (:362-371), which is integral plus double-integral action on a static plant, with no anti-windup when the power clips, and the 'measured' quantity is the cooperativity itself. (c) simulate_spin_echo (pulse_sequence.py:227) is only correct for a 90 degree excitation, and the ernst_angle docstring gives (1-E1)/(1+E1) where the value is its square root. (d) susceptibility_adapter.py swaps the slab and sphere factors (a slab normal to B0 has no shift before the Lorentz correction, a sphere has none after it) and applies static dephasing to spin-echo signals, where it refocuses; the effect is about 2 Hz at 45 mT, so only the labels matter.

**Proposed fix.** Estimate T2* from the unapodised signal; divide the lock time by T1 and switch to a positional PI with clamped integrator on a measurable observable; restrict or generalise the spin-echo formula and correct the docstring; relabel the susceptibility factors and skip dephasing for refocused sequences. One short test each.

### Capabilities the reviewer proposed

- First-principles single-sided acquisition simulator: Bloch/EPG evolution over the magpylib 3D B0 and B1 maps with finite-bandwidth pulses, slice selection by the static gradient, CPMG in grossly inhomogeneous fields (stimulated echoes, flip-angle spread, diffusion), coil Q and ring-down, and a pre-polarisation coil power model. It would output the sensitive-volume map and a self-consistent SNR, resolution and scan time, replacing the hand-set voxel, bandwidth and timing numbers and becoming the acceptance test for the Phase 4, 6 and 9 milestones.
- Time-domain virtual receiver: synthesise the coil EMF (NMR signal, coil and body thermal noise, Larmor-band interference), pass it through matching and coil Q, the up-converter (gain, noise, polynomial non-linearity, LO phase noise), a regenerative maser model with regime guard, gain-bandwidth product, compression and gain drift, then LNA, down-conversion and an ADC at its real sample rate, and measure SNR against the analytic Friis budget. Include reference-coil adaptive interference cancellation and a gain lock driven by a measurable pilot tone, so risks R2, R6, R9 and R10 are answered by one model.
- Uncertainty-aware imaging and quantification benchmark: a forward model on a finer grid than the reconstruction, reconstruction with imperfect or jointly estimated field maps, a singular-value encoding-quality metric usable as a design objective for magnet and gradient coils, and Cramer-Rao or Monte-Carlo propagation of the budgeted noise into T1, T2 and proton-density maps and into lesion detectability (ROC against scan time) for the fat, muscle and haemorrhage phantoms.

## Magnetics, shimming and control (twin)

Scope: twin magnetics, shimming and control (2D multipole Halbach, 3D magpylib split ring and Biot-Savart shim coils, single-sided magnets, disturbance/stray-field/shield environment, Hall feedback and closed loop, CNN/MLP/LSTM controllers, PPO, training and study scripts, ONNX export, benchmarks), plus the hardware files that consume these results (shim firmware, housing, calibration maps). Read-only; every number below was computed with single-purpose snippets on 2 threads against twin:src. Reproduction scripts are kept in scratch:audit_magnetics_control (a temp folder; copy anything worth keeping).

Main conclusions. (1) The three headline buildability figures are not what the modelled hardware does: the 3D yields (76/20/4 %) and the 89 % closed-loop figure come from a least-squares shim whose ridge constant is mis-scaled by about 100x for the Biot-Savart coils; with a correctly scaled or bounded solve the same code gives 100/96-100/76-98 % and about 100 % in range across seeds, at 0.1-1 W of coil power instead of 18 mW. (2) The 2D Halbach model has segmentation harmonics of the wrong order and size; with the exact ones an 8-segment 7/15 mm ring is 0 % yield, not 93 %. (3) The stray-field and shield chain is the least supported part of the design: the twin's own 3D Marble magnet gives 35-58 mT at the maser position the housing uses, in line with B0, and that saturates the 1 mm mu-metal can whose 61.2 dB the hardware BOM relies on. (4) The learned-controller results rest on a biased disturbance generator (the shipped CNN is worse than no shim on mirrored disturbances), a training loop that cannot learn at microtesla scale, and a PPO trainer with two real bugs.

Checked and found correct: barrel ring formulas against magpylib (1.6e-13 relative, on and off axis); 3D split ring gives 49.98 mT along +x; using Bx for coil influence is accurate to 0.1 uT at 1 A; LeastSquaresShimmer normal equations; GAE; DAC quantiser; the absolute-mode sensor path (it behaves as an integrator; a variant I tried was not better); midplane scoring is representative for the 0.5 mm diamond; Marble flat region at 14.2-15.6 mm.

Checkpoints are git-ignored, so none ship. The local copies in ~/source/repos/nv-maser-twin/checkpoints still load: best.pt strict-loads into the current CNNController and reproduces the recorded 1.23x; best_ppo.pt is an MLP policy that loads only with its stored config; model.onnx holds the best.pt weights, not the sensor-trained ones.

Not re-reported because the repos already document them: coil radius 15.5 vs 16.5 mm and the cavity-can clash, the cavity section crash in real_3d_shimming_study.py, the unwinnable default training task, the server and export falling back to an untrained network, stale 98 %/36 % yields in the hardware docs. One web lookup for the MLX90393 datasheet failed (quota), so that item rests on the firmware's own constants.

| # | Severity | Kind | Finding |
|---|---|---|---|
| 1 | critical | bug | 3D shim solve is over-regularised: ridge=1e-8 is an absolute T^2/A^2 constant that suppresses 6 of 8 coil modes, so the published 3D yields (76/20/4 %) and the 89 % closed-loop figure understate the modelled hardware |
| 2 | high | physics-error | 2D Halbach model: segmentation harmonics have the wrong order (spurious kN-1) and amplitude, and ideal_b0 uses sin(pi/N)/(pi/N); the 8-segment 93 % yield is an artefact |
| 3 | high | physics-error | Imaging-magnet stray field and mu-metal shield are not modelled consistently with the twin's own 3D magnet or the hardware layout: the real stray is 35-58 mT in line with B0 and saturates the 1 mm can, so 61.2 dB (30 mT to 26 uT) does not hold |
| 4 | high | bug | PPO trainer: evaluation reseeds the shared training env, so every rollout after the first replays the same 128 disturbances, and log-probabilities are evaluated on clamped actions |
| 5 | high | bug | DisturbanceGenerator samples wave-vectors only in the first quadrant, uses rad/mm where the config says cycles across the grid, and ties the transient rate to the call rate; the shipped CNN does worse than no shim on mirrored disturbances |
| 6 | high | bug | Supervised controller training is not scale-invariant: with the loss in T^2 and raw-Tesla inputs on a 50 mT carrier, nothing is learned at realistic microtesla disturbance levels |
| 7 | medium | inconsistency | The headline closed-loop result (89 % of the time in range) is one seed; across seeds the same script averages 41 %, range 0-98.5 % |
| 8 | medium | infra | Train/eval leakage under the shipped default.yaml, unseeded training, a sweep that overwrites best.pt, and artefacts without provenance; two shipped hardware reference maps no longer match the model |
| 9 | medium | missing-feature | ClosedLoopSimulator scores each step on the same disturbance sample it measured (no sample-to-actuation delay), and the firmware it is said to match scans the Hall array in at least 19 ms with a range that cannot hold 50 mT |
| 10 | medium | inconsistency | Config switches and documented features that no code implements: copper-wall eddy lag, two-node thermal model, LSTM memory, train_rl --config |
| 11 | medium | physics-error | Default barrel imaging magnet has no sweet spot at its stated target: saddle at 5.2 mm and 147 mT, and 34 mT falling at 3.8 T/m at 20 mm; two magnet types are placeholders |
| 12 | low | bug | RL reward-shaping terms are 35 to 1e6 times larger than the variance reward and are levels rather than improvements; the default ProbeShimmingEnv is outside coil authority |

### Magnetics, shimming and control 1: 3D shim solve is over-regularised: ridge=1e-8 is an absolute T^2/A^2 constant that suppresses 6 of 8 coil modes, so the published 3D yields (76/20/4 %) and the 89 % closed-loop figure understate the modelled hardware

- **Severity:** critical. **Kind:** bug. **Effort:** S. **Confidence:** High: the published numbers were reproduced exactly, then only the ridge was changed.
- **Files:** `twin:scripts/real_3d_shimming_study.py:51-53`, `twin:scripts/real_3d_shimming_study.py:158-163`, `twin:src/nv_maser/model/lstsq_baseline.py:43`, `twin:src/nv_maser/model/lstsq_baseline.py:65-68`, `twin:src/nv_maser/config.py:653-661`, `twin:tests/test_halbach_3d.py:67-83`, `twin:docs/RESULTS.md:58-93`, `twin:README.md`, `hardware:README.md:66-67`

**Evidence.** LeastSquaresShimmer adds (ridge/num_coils) to the Gram matrix in raw T^2/A^2. For the Biot-Savart coils the centred Gram eigenvalues over the active zone are [2.06e-9, 1.70e-9, 1.74e-10, 6.9e-11, 1.2e-11, 1.2e-11, 2.8e-14, 9.0e-15]; ridge=1e-8 adds 1.25e-9, i.e. shrink factors [0.62, 0.58, 0.12, 0.05, 0.009, 0.009, 0, 0]. Re-running the study's 50 builds per tier: ridge=1e-8 reproduces RESULTS.md exactly (median 8.39/15.63/22.83 uT, yield 76/20/4 %, 17.9 mW). ridge=1e-10: 2.78/3.16/4.25 uT, yield 100/96/76 %, median coil power 103/387/660 mW, currents within 1 A. Bounded least squares (scipy lsq_linear, |I| <= 1 A): 2.68/2.83/3.30 uT, yield 100/100/98 %, 0.52/1.07/1.29 W. Closed-loop stress test: seed 42 goes from 89.0 % / 9.70 uT to 100 % / 3.18 uT; 12 disturbance seeds 41.2 % to 99.8 %; 12 magnet builds 63.5 % to 100 %. The true vector |B| confirms the result (2.748 uT against 2.749 uT linearised). Same root cause in training: current_penalty_weight=1e-6 shrinks the 2D polynomial coil modes by [0.96, 0.96, 0.82, 0.75, 0.54, 0.41, 0.41, 0.26]; the config comment compares it with field_scale_factor^2 rather than the variance per A^2 over the active zone. Repro: scratch:audit_magnetics_control/chk_ridge3d.py and scratch:audit_magnetics_control/chk_closed_loop5.py

**Proposed fix.** Make the regulariser scale-free and physical. (a) Solve the static shim as bounded-variable least squares (scipy.optimize.lsq_linear with +/-max_current) or truncated SVD. (b) If a penalty is wanted, express it as coil power: minimise Var(B) + mu*R*sum(I^2), or use ridge_rel*trace(G)/C. (c) Have the study print the yield-versus-power curve, since the real trade is 18 mW against 0.1-1 W next to the magnets. (d) Add a test that the solver residual is within a few percent of the bounded optimum and update tests/test_halbach_3d.py. (e) Regenerate RESULTS.md, both READMEs and the hardware targets table. Note the 8-loop layout has only 6 effective modes (singular values 45, 41, 13, 8.3, 3.4, 3.4, 0.17, 0.10 uT rms per A), which is a coil-layout improvement opportunity.

### Magnetics, shimming and control 2: 2D Halbach model: segmentation harmonics have the wrong order (spurious kN-1) and amplitude, and ideal_b0 uses sin(pi/N)/(pi/N); the 8-segment 93 % yield is an artefact

- **Severity:** high. **Kind:** physics-error. **Effort:** M. **Confidence:** High: analytic derivation and magpylib agree to 4 digits.
- **Files:** `twin:src/nv_maser/physics/halbach.py:6-9`, `twin:src/nv_maser/physics/halbach.py:63-100`, `twin:src/nv_maser/config.py:65`, `twin:src/nv_maser/config.py:151-162`, `twin:tests/test_halbach.py:44-48`, `twin:tests/test_halbach.py:70-83`, `twin:scripts/halbach_tolerance_study.py`, `twin:docs/RESULTS.md:41-56`

**Evidence.** Symmetry: for a K=2 ring of N identical segments magnetised at 2*phi_j, B*(z) = sum c_p z^p with c_p proportional to sum_j exp(-i p phi_j), non-zero only for p = kN. The bore field therefore has harmonics r^(kN) cos(kN theta) only (order n = kN+1). The code also adds n = kN-1 (r^(kN-2)), which cannot exist. Magpylib check with 8 uniformly magnetised 45-degree CylinderSegments (r 7/15 mm, 2 m long): Bx on a circle contains only m = 8, 16, 24. The m=8 amplitude extrapolated to r_in is -0.2946 B0, matching the closed form (-1)^k (m+1)/(m+2) * 2/(m ln(r2/r1)) * (1-(r1/r2)^m); the code has +0.0312 at m=8 (9.4x too small) plus a spurious 0.0417 at m=6. Centre field: magpylib 0.96063 T = Br ln(r2/r1) sin(2pi/N)/(2pi/N); ideal_b0_tesla returns 1.03978 T (+8.2 % at N=8, +2.0 % at N=16). Consequence: a perfect 8-segment ring has 27.5 uT std over the active zone (23.6 uT after least-squares shim) against the 11.36 uT limit; the code gives 9.3 and 8.6 uT. Re-running the study logic with 200 builds: current code reproduces RESULTS.md (8 segments 93/48.5/29.5/3 %); with the exact harmonics 8 segments give 0/0/0/0 %, while 16 and 24 segments barely move (100/94.5/86/25 and 100/99/93.5/39.5 %). Two tests pin the wrong behaviour (test_harmonics_at_kN_pm_1, test_ideal_b0_formula). Repro: scratch:audit_magnetics_control/chk_halbach.py and scratch:audit_magnetics_control/chk_halbach3.py

**Proposed fix.** Replace compute_segmentation_harmonics with the exact annular-sector coefficients at orders n = kN+1 only (formula above; offer the discrete-bar variant (kN+1)(r/R)^(kN) as an option). Change ideal_b0_tesla and the three docstrings to sin(2pi/N)/(2pi/N). Derive the manufacturing-error spectrum from the same per-segment integral instead of a flat spectrum. Add a magpylib regression test, update the two pinned tests, and regenerate the 2D table and the hardware reference maps.

### Magnetics, shimming and control 3: Imaging-magnet stray field and mu-metal shield are not modelled consistently with the twin's own 3D magnet or the hardware layout: the real stray is 35-58 mT in line with B0 and saturates the 1 mm can, so 61.2 dB (30 mT to 26 uT) does not hold

- **Severity:** high. **Kind:** physics-error. **Effort:** M (L including the shield-magnet coupling model). **Confidence:** High on the computed fields and geometry; medium-high on the saturation thresholds (textbook B_sat of 0.75-0.8 T and a flux-gathering estimate).
- **Files:** `twin:src/nv_maser/physics/disturbance.py:75-145`, `twin:src/nv_maser/physics/shielding.py:47`, `twin:src/nv_maser/physics/shielding.py:141-185`, `twin:src/nv_maser/physics/shielding.py:309-361`, `twin:scripts/real_3d_shimming_study.py:140-150`, `twin:docs/RESULTS.md:85`, `hardware:cad/probe-housing/generate_probe_housing.py:3-45`, `hardware:bom/mechanical/maser_halbach_bom.csv:9`, `hardware:docs/SUBSYSTEMS.md:68`, `hardware:assembly/phase1-maser-assembly.md:32-33`

**Evidence.** (1) The disturbance model is a z-directed point dipole of 20.7 A m^2 (150 g) placed 50 mm to the side: -16.6 mT at the maser. The magnet modelled elsewhere in the twin (MarbleMagnetConfig) is 947 g, 145.8 A m^2, magnetised along x. Its x half-span (38.8 mm) plus the shield radius (28 mm) is 66.8 mm, so the 50 mm lateral position lies inside the hardware. (2) The housing puts the maser behind the magnet on its axis. Evaluating the twin's own magpylib Marble model there: 70 mm behind the top face B = (-58.3, 0, 0) mT; 83 mm: (-35.2, 0, 0) mT with dBx/dz = -1.26 T/m and 71 uT std across the 6x6 mm zone; 100 mm: -20.1 mT. This lies in the plane of the Halbach dipole field, so it changes |B| at first order, whereas the modelled Bz would only add in quadrature (Bz^2/2B0). (3) shielding.py uses a constant mu_r = 5e4 with no saturation. Flux gathering gives a wall flux density of about 1.5 B_ext R/t (sphere) or 2 B_ext R/t (cylinder, transverse field). For R = 27.5 mm, t = 1 mm the wall reaches 0.75 T at 18 mT (sphere) or 13.6 mT (cylinder); the 30 mT the script assumes would need 1.24-1.65 T, and 35-58 mT would need 1.9-3.2 T. (4) The split ring's own leakage at r = 27 mm is 8.6-15.5 mT mean (27.6 mT peak), 5 mm from a high-permeability wall. Neither that flux loading nor the wall's effect on B0 and homogeneity is modelled, although r_mid and gap are tuned to 1e-4. Repro: scratch:audit_magnetics_control/chk_stray_field.py

**Proposed fix.** (a) Replace the point dipole with the actual magnet collection: evaluate build_marble_single_sided_magnet (or the barrel) at the maser position and orientation taken from one shared geometry config, and add the vector field before taking |B|. (b) In shielding.py compute the wall flux density and derate or raise when it exceeds about 0.4-0.5 T (iterate mu_r(B) from a B-H table); support a high-saturation outer layer. (c) Add a geometry check that magnet, shield and housing do not overlap. (d) Model the shield-Halbach coupling and re-tune r_mid and gap with the can present. (e) Until then mark the 61.2 dB figure and the stress-test stray term as unvalidated in RESULTS.md and in the hardware BOM and SUBSYSTEMS.md.

### Magnetics, shimming and control 4: PPO trainer: evaluation reseeds the shared training env, so every rollout after the first replays the same 128 disturbances, and log-probabilities are evaluated on clamped actions

- **Severity:** high. **Kind:** bug. **Effort:** S. **Confidence:** High: both effects measured directly.
- **Files:** `twin:src/nv_maser/rl/ppo.py:115-151`, `twin:src/nv_maser/rl/ppo.py:303-337`, `twin:src/nv_maser/rl/ppo.py:352`, `twin:src/nv_maser/rl/ppo.py:462-463`, `twin:src/nv_maser/rl/env.py:76-81`, `twin:scripts/train_ppo.py:28`

**Evidence.** (a) PPOTrainer.evaluate() calls self.env.reset(seed=10_000+ep) on the env used for collection, and env.reset(seed) replaces disturbance_gen.rng. train() evaluates after every update, so each later collect_rollout() starts from the identical generator state. Measured with a spy on reset: rollouts 2, 3 and 4 produce identical disturbance sequences (18 unique of 36 episodes over 4 rollouts). With the defaults that is two distinct sets of 128 disturbances for a 50k-step run. (b) forward() computes log_prob on the raw sample but returns and stores the clamped action; evaluate() scores the clamped action. With unchanged weights the importance ratio should be 1. It is 1.000000 on unclamped samples but 1.02-11.4 (median 1.96) on the 14.7 % of samples with a clamped dimension, and median 4.4 (max 596) once the policy mean nears 0.9 A, against a clip window of 0.8-1.2. (c) With the MLP encoder (the train_ppo.py default) Dropout is active in update() but not in the rollout: ratio 0.84-1.35 on unclamped samples with unchanged weights. The recorded PPO result is 1.07x against 1.24x for least squares. Repro: scratch:audit_magnetics_control/chk_ppo.py and scratch:audit_magnetics_control/chk_ppo2.py

**Proposed fix.** Use a separate evaluation env (or save and restore the generator state) and draw training seeds from a SeedSequence. Store the pre-clamp action in the buffer and clamp only when calling env.step, or use a tanh-squashed Gaussian with the Jacobian term. Remove Dropout from the PPO encoder. Report the time limit as truncated and bootstrap from it. Add tests: two consecutive rollouts differ; evaluate(obs, stored_action) returns the stored log-probability.

### Magnetics, shimming and control 5: DisturbanceGenerator samples wave-vectors only in the first quadrant, uses rad/mm where the config says cycles across the grid, and ties the transient rate to the call rate; the shipped CNN does worse than no shim on mirrored disturbances

- **Severity:** high. **Kind:** bug. **Effort:** S (plus a retrain). **Confidence:** High.
- **Files:** `twin:src/nv_maser/physics/disturbance.py:176-190`, `twin:src/nv_maser/physics/disturbance.py:218`, `twin:src/nv_maser/physics/disturbance.py:255-262`, `twin:src/nv_maser/config.py:174-189`, `twin:config/default.yaml:28-29`, `twin:docs/RESULTS.md:22-39`

**Evidence.** kx and ky are both drawn from uniform(min, max) > 0, so mode directions span only 3.8-86.2 degrees. Over 4000 samples corr(dB/dx, dB/dy) = +0.47 and corr(xy term, x^2+y^2 term) = +0.75; an isotropic source gives 0. The local supervised checkpoint ~/source/repos/nv-maser-twin/checkpoints/best.pt reproduces the recorded result on fresh samples (3343 uT, 1.233x, against least squares 3311 uT, 1.244x). On the same samples mirrored in y it leaves 4375 uT (0.942x, worse than no correction) while least squares is unchanged. So the statement that the CNN is at the linear optimum holds only on the biased distribution. Units: the phase is kx*x[mm], so max_spatial_freq = 1.5 means 1.5 rad/mm = 2.39 cycles across the 10 mm grid (1.43 across the active zone), not the documented at most about 2 cycles across grid. Implementing the documented meaning changes the least-squares baseline from 1.25x to 1.60x; the 3D stress test relies on the rad/mm reading. Transients: _maybe_spawn_transient uses p = rate x 1 ms per generate() call, so a configured 20 Hz gives 22 per second at a 1 ms loop, 199 at 100 us and 2.2 at 10 ms. Repro: scratch:audit_magnetics_control/chk_dist.py and scratch:audit_magnetics_control/chk_ckpt.py

**Proposed fix.** Sample a direction angle uniformly in [0, 2pi) and a magnitude separately. Put the unit in the field name (rad_per_mm) or convert from cycles with 2pi/extent. Spawn transients from a Poisson process in elapsed time and expose dt. Add tests for isotropy (correlations near 0), for the documented wavelength and for rate independence of the step size. Retrain, re-record the controller table, and add a mirrored and rotated evaluation set to eval_baseline.py.

### Magnetics, shimming and control 6: Supervised controller training is not scale-invariant: with the loss in T^2 and raw-Tesla inputs on a 50 mT carrier, nothing is learned at realistic microtesla disturbance levels

- **Severity:** high. **Kind:** bug. **Effort:** S-M. **Confidence:** High: four short training runs differing only in units and carrier.
- **Files:** `twin:src/nv_maser/model/controller.py:87-97`, `twin:src/nv_maser/model/controller.py:139-148`, `twin:src/nv_maser/model/controller.py:208-220`, `twin:src/nv_maser/model/loss.py:51-57`, `twin:src/nv_maser/model/training.py:67-71`, `twin:src/nv_maser/model/training.py:130-139`, `twin:src/nv_maser/rl/ppo.py:106-113`

**Evidence.** Same physical task in every run (3 modes, 50 uT amplitude, k <= 0.2 rad/mm, coils 0.1 mT/A), 3000 samples, 12 epochs, CPU. As shipped, the validation loss stays at 1.07e-10 T^2 from the first to the best epoch and the trained CNN gives 0.94x (worse than no shim), where least squares gives 70x. With the identical problem expressed in units of 0.1 mT (all field quantities x1e4, penalty x1e8) the same code learns: validation loss 1.0e-2 to 4.8e-4, 5.3x, and 7.1x with the carrier also removed. Gradients of a 1e-10 loss sit far below Adam's eps of 1e-8, and the first BatchNorm sees a 0.05 T carrier with zero padding. The default task trains only because its disturbances are 5 mT. The PPO path already centres and scales its input (ppo.py:106-113); the supervised models do not. Repro: scratch:audit_magnetics_control/chk_train_scale.py

**Proposed fix.** Put normalisation inside the model so it is exported with it: subtract the per-sample mean and divide by a reference scale (for example field_scale_factor times max_current, or a config field). Compute the loss on the normalised field and replace the absolute current penalty with a relative one. Add a test that the training improvement is unchanged when all field quantities are rescaled by 1e-2 and 1e2.

### Magnetics, shimming and control 7: The headline closed-loop result (89 % of the time in range) is one seed; across seeds the same script averages 41 %, range 0-98.5 %

- **Severity:** medium. **Kind:** inconsistency. **Effort:** S. **Confidence:** High.
- **Files:** `twin:scripts/real_3d_shimming_study.py:103-176`, `twin:scripts/eval_baseline.py:125-172`, `twin:docs/RESULTS.md:83-93`, `twin:README.md`

**Evidence.** Reproduced 89.0 % and 9.70 uT (shim off: 0 % and 17.89 uT) with disturbance seed 42 and magnet seed 42. That magnet's static-shim residual is 11.30 uT against the 11.36 uT limit, so the outcome sits on a knife edge. Same code with disturbance seeds 0-11: time in range 0, 0, 0, 97, 93, 5, 0, 31.5, 75.5, 98.5, 0, 94.5 % (mean 41.2 %, standard deviation 43.8). Magnet seeds 0-11 with disturbance seed 42: mean 63.5 %, range 0-99.5 %. Sparse sensing and transients are not the cause (full-field feedback 40.5 %, no transients 48.4 %); the over-regularised solver of the first finding is. eval_baseline.run_closed_loop likewise compares controllers on a single disturbance realisation (seed 42) whose phase moves 0.03 rad during the 50 ms run. Repro: scratch:audit_magnetics_control/chk_closed_loop3.py

**Proposed fix.** Loop the stress test over several magnet builds and disturbance seeds; report the median, the interquartile range and the share of runs at least 95 % in range, and print the seeds. Do the same in eval_baseline.run_closed_loop (mean with a confidence interval over at least 30 realisations). Run a small multi-seed version in CI.

### Magnetics, shimming and control 8: Train/eval leakage under the shipped default.yaml, unseeded training, a sweep that overwrites best.pt, and artefacts without provenance; two shipped hardware reference maps no longer match the model

- **Severity:** medium. **Kind:** infra. **Effort:** M. **Confidence:** High.
- **Files:** `twin:config/default.yaml:41`, `twin:src/nv_maser/main.py:64-99`, `twin:src/nv_maser/model/training.py:87-115`, `twin:src/nv_maser/model/training.py:241-259`, `twin:scripts/run_sweep.py:49-55`, `twin:src/nv_maser/export/onnx_export.py:51-80`, `twin:scripts/train_sensor_controller.py:40-41`, `twin:scripts/train_sensor_controller.py:135`, `twin:tests/test_onnx_export.py:74-88`, `twin:docs/RESULTS.md:226-228`, `hardware:calibration/halbach_16seg_precision_ref.npz`, `hardware:calibration/halbach_24seg_precision_ref.npz`, `hardware:calibration/README.md:10-13`

**Evidence.** (a) default.yaml sets disturbance.seed: 42, while the SimConfig default is None. cmd_evaluate and eval_baseline build a fresh FieldEnvironment and call generate_training_data(500); with that seed the 500 test fields are bit-identical to the first 500 training fields (np.array_equal is True; the train split is samples 0-8999). (b) Trainer never seeds torch or numpy, so weights and shuffling differ per run. (c) run_sweep.py trains 9 configurations with the default checkpoint_dir, each overwriting checkpoints/best.pt; the survivor is the last run (LSTM), which the default CNN loaders cannot load. (d) best.pt meta holds only arch, grid_size and num_coils, so nothing ties it to the coil basis, current limit, B0 or code version. ONNX files have empty metadata_props. Both the export command and train_sensor_controller.py write checkpoints/model.onnx: the local file matches best.pt (max difference 1.2e-4 A) and differs from sensor_best.pt by up to 1.98 A, while RESULTS.md describes model.onnx as the sensor-trained export. The only onnxruntime test checks the output shape of a random model. (e) Regenerating halbach_16seg_precision_ref.npz and halbach_24seg_precision_ref.npz with their stated parameters gives rms differences of 55.6 and 45.4 uT over the active zone and a correlation of -0.17 (uniformity 3356 to 2870 ppm and 2740 to 2344 ppm); the 3D reference still matches bit for bit. The maps predate commit cea1793 (cos(n theta) changed to cos((n-1) theta)). The same change explains the 2D yield rows marked Not traced: evaluating with cos(n theta) reproduces the old 1.5/0/0, 61.5/5.5/2.5 and 82/15/5.5 % exactly. Repro: scratch:audit_magnetics_control/chk_leak.py and scratch:audit_magnetics_control/chk_calib.py

**Proposed fix.** Draw evaluation data from a separate stream (SeedSequence.spawn or seed plus offset) and assert it is disjoint from training. Add training.seed and seed torch, numpy and the DataLoader. Give each sweep run its own checkpoint_dir. Store the model config, a coil-basis hash, a physics-config hash, the git SHA and the normalisation in checkpoint meta and in ONNX metadata_props, and verify them on load. Use distinct default ONNX names and add a PyTorch-versus-onnxruntime numeric parity test. Regenerate the two hardware maps from a script that records the twin commit, and replace Not traced with the cea1793 explanation.

### Magnetics, shimming and control 9: ClosedLoopSimulator scores each step on the same disturbance sample it measured (no sample-to-actuation delay), and the firmware it is said to match scans the Hall array in at least 19 ms with a range that cannot hold 50 mT

- **Severity:** medium. **Kind:** missing-feature. **Effort:** M. **Confidence:** High for the twin behaviour and the firmware arithmetic (taken from its own constants); medium on MLX90393 behaviour beyond those constants, check the datasheet.
- **Files:** `twin:src/nv_maser/physics/closed_loop.py:162-204`, `twin:src/nv_maser/physics/closed_loop.py:256-261`, `twin:src/nv_maser/physics/feedback.py:46-62`, `twin:src/nv_maser/physics/feedback.py:107-115`, `twin:src/nv_maser/config.py:731-735`, `hardware:firmware/shimming-controller/src/main.cpp:64-102`, `hardware:firmware/shimming-controller/src/main.cpp:144-152`, `hardware:firmware/shimming-controller/include/shim_config.h:8-23`, `hardware:firmware/shimming-controller/README.md:3-9`

**Evidence.** In _step the disturbance is generated at time t, measured, corrected and then scored against that same sample. Computation latency only shortens coil settling and the dt_disturbance_us argument is never used, so the loop rate cannot affect the score. The firmware reads 16 sensors one after another with delayMicroseconds(1200) each: at least 19.2 ms per scan (about 50 Hz), not the 1 kHz that the twin and the firmware README state. It scales int16 counts by 0.15 uT per count, which is +/-4.9 mT full scale, for a 50 mT Bx. Its control law is I = clip(I + 0.5 K (B - B0)) on 16 raw readings; the twin simulates reconstruct-then-solve with unit gain, and no code exports the 8x16 K matrix (the firmware ships K = 0). Re-scoring the stress scenario (correctly scaled solver, 6 seeds) with currents held while the disturbance advances: at 1 kHz 99.8 % becomes 98.5 % in range; with a 20 ms scan 99.2 % becomes 91.7 % (worst 27 uT). Sensor noise up to 2 uT changes little (3.23 to 3.37 uT). Minor: readings are taken at the nearest grid node but reconstructed at nominal coordinates (60-79 um offset, 2.5-3.7 % error on a pure gradient). Repro: scratch:audit_magnetics_control/chk_latency.py

**Proposed fix.** Advance the disturbance on a fine clock, hold currents between controller updates and score every sub-step. Model per-sensor acquisition time, range, step size and noise in HallSensorArray (new FeedbackConfig fields, bilinear sampling at the true positions). Add the firmware's incremental law as a controller mode, plus an exporter that writes K (solver composed with reconstruction) and golden test vectors. In the firmware pick a gain and resolution that cover 50 mT, or use burst mode, and state the real loop rate.

### Magnetics, shimming and control 10: Config switches and documented features that no code implements: copper-wall eddy lag, two-node thermal model, LSTM memory, train_rl --config

- **Severity:** medium. **Kind:** inconsistency. **Effort:** S each (M for real sequence training). **Confidence:** High.
- **Files:** `twin:src/nv_maser/config.py:785-793`, `twin:src/nv_maser/config.py:923-944`, `twin:src/nv_maser/physics/halbach_3d.py:107-113`, `twin:src/nv_maser/physics/thermal.py:54-70`, `twin:src/nv_maser/physics/thermal.py:154-176`, `twin:src/nv_maser/model/controller.py:151-220`, `twin:docs/adr/ADR-004-temporal-controller-lstm.md`, `twin:scripts/train_rl.py:111-115`, `twin:scripts/train_rl.py:213-236`, `twin:tests/test_cli.py:80-95`

**Evidence.** A search of src shows that eddy_time_constant_us, use_two_node_ode, diamond_heat_capacity_j_per_c, housing_heat_capacity_j_per_c, housing_to_ambient_resistance_c_per_w and sensor_bandwidth_hz are read nowhere. halbach_3d.py says the 0.565 ms eddy lag of the copper wall is modelled through FeedbackConfig.eddy_time_constant_us, but CoilDynamics uses only L/R (36 us), so shim fields pass through the can instantly. ThermalModel.temperature_at draws independent N(0, 0.1 C) noise at every 1 ms query (no thermal mass), and ThermalState.effective_coil_time_constant_us always returns inf. LSTMController feeds a length-1 sequence and discards the state: the output for frame B after three frames of A equals the output for B alone (torch.equal is True), while ADR-004 (Accepted) specifies sequence input and a preserved hidden state. train_rl.py parses --config into cfg, then train() builds ShimmingEnv() and the policy from defaults; the README lists train_rl.py --config my_config.yaml and the test checks only the exit code. Repro: scratch:audit_magnetics_control/chk_vector.py

**Proposed fix.** Implement or remove each one. Add a first-order eddy low-pass on the coil field in ClosedLoopSimulator, with the time constant taken from the can geometry. Implement the two-node RC thermal model with correlated noise, or delete the fields. Give LSTMController an explicit (h, c) interface and sequence training, or rename it and amend ADR-004. Pass cfg into train() in train_rl.py and assert that an override takes effect. Add a test that every config field is referenced by code.

### Magnetics, shimming and control 11: Default barrel imaging magnet has no sweet spot at its stated target: saddle at 5.2 mm and 147 mT, and 34 mT falling at 3.8 T/m at 20 mm; two magnet types are placeholders

- **Severity:** medium. **Kind:** physics-error. **Effort:** M. **Confidence:** High.
- **Files:** `twin:src/nv_maser/config.py:1135-1194`, `twin:src/nv_maser/physics/single_sided_magnet.py:286-293`, `twin:src/nv_maser/physics/single_sided_magnet.py:348-368`, `twin:src/nv_maser/physics/single_sided_magnet.py:495-498`, `twin:src/nv_maser/physics/single_sided_magnet.py:559-647`, `twin:tests/test_single_sided_magnet.py:171-205`, `twin:docs/adr/ADR-023-depth-limit-snr-budget-analysis.md:154`

**Evidence.** The ring formulas are right: on-axis and off-axis Bz agree with magpylib to 1.6e-13 relative. But for the default rings the only point with dBz/dz = 0 is at 5.18 mm, with 147.1 mT and a second derivative of -8498 T/m^2. At the configured target_depth_mm = 20 the field is 34.4 mT, falling at about 3.8 T/m (59.2 mT at 15 mm, 21.0 mT at 25 mm). validate_sweet_spot_milestone on the default returns pass = False (1.7e6 ppm), while decision records describe a 50 mT sweet spot at 20 mm; target_depth_mm and target_b0_tesla are used by no solver. _u_shaped_on_axis models two coaxial rings and returns Bz, although the field over the gap of a U magnet is parallel to the surface. The type halbach_single_sided raises ValueError. field_map_2d for non-barrel types copies the on-axis value to every lateral position, so a volumetric uniformity check on the Marble type would see no lateral variation. The tests assert only that a sweet spot exists inside the computation extent. Repro: scratch:audit_magnetics_control/chk_barrel.py

**Proposed fix.** Add a small optimiser (scipy) over ring radii, heights, recesses and polarities that enforces B = target and dB/dz = 0 and minimises the second derivative at the target depth under a mass limit, and ship its result as the default; or make Marble the default and label the barrel as an example. Route non-barrel field maps through magpylib. Implement or remove the two placeholder types. Add a test that the default configuration meets the Phase-2 milestone, or is an explicit expected failure.

### Magnetics, shimming and control 12: RL reward-shaping terms are 35 to 1e6 times larger than the variance reward and are levels rather than improvements; the default ProbeShimmingEnv is outside coil authority

- **Severity:** low. **Kind:** bug. **Effort:** S. **Confidence:** High.
- **Files:** `twin:src/nv_maser/rl/env.py:136-150`, `twin:src/nv_maser/rl/probe_env.py:83-87`, `twin:src/nv_maser/rl/probe_env.py:191-192`, `twin:src/nv_maser/config.py:679-690`

**Evidence.** With training.reward_shaping = True a zero action earns 1.79e-4 (0.1 x a gain budget of 0.0018, refreshed only every tenth step), while the best possible one-step variance reward (least squares) is 5.1e-6. The bonus is 35 times the task signal and is paid every step whatever the action, although the config text says it adds the gain-budget improvement. ProbeShimmingEnv with use_probe_reward = True adds 0.1 x SNR in dB = 5.42 per step, about 1e6 times the variance term (and x1e4 again under PPO's reward_scale), while its docstring calls the weight small relative to the variance reduction term. Its default stray field (mean -32.6 mT, 4.26 mT std, 2.46 mT/mm over the active zone) needs 2.5-4.3 A on four coils against a 1 A limit and 1.0 mT/mm of gradient authority. Both shaping options are off by default. Repro: scratch:audit_magnetics_control/chk_ppo.py

**Proposed fix.** Shape with differences of a normalised potential (for example log variance or gain budget), computed every step. Normalise the variance reward by the initial variance. Default the probe env to the shielded stray field, or scale the coil authority. Add a test that a zero action earns no positive shaped reward.

### Capabilities the reviewer proposed

- Shield, magnet and stray-field co-simulation with saturation. Model the mu-metal can (and candidate multi-layer stacks with a high-saturation outer layer) as a soft-magnetic body with a B-H curve, using magpylib-material-response or a small magnetostatic FEM, driven by the actual 3D imaging magnet at the housing position and by the split ring 5 mm inside the wall. Outputs: wall flux-density map, residual vector field and gradient at the diamond, the shift in B0 and in homogeneity caused by the can, and a search over separation, wall thickness and layer count that meets the 11.4 uT limit. This replaces the unvalidated 61.2 dB figure that both repos depend on.
- Firmware-in-the-loop shim controller. From the twin, generate the 8x16 gain matrix (bounded or power-aware least squares composed with the Hall reconstruction) as a C header with golden input/output vectors. Simulate the exact firmware law in the twin: sequential Hall scan timing, sensor range, step size and noise, incremental gain with anti-windup, DAC quantisation, coil L/R and copper-can eddy lag, with currents held between updates and scoring on every sub-step. Add a host-compiled build of the firmware control function to CI and compare it with the twin on the golden vectors, and report stability margin against loop gain and scan time.
- Tolerance-aware magnet and shim co-design. (a) A bar-assignment optimiser that takes the measured remanence and angle of each purchased bar and chooses pockets to cancel low-order harmonics, with predicted yield before and after and a pocket table for the jig. (b) Robust optimisation of ring geometry (radius, gap, bar size, segment count) for yield at the masing limit instead of a single ideal-parts tuning. (c) Shim-coil layout optimisation for conditioning: the present 8 loops give only 6 usable modes (singular values 45, 41, 13, 8.3, 3.4, 3.4, 0.17, 0.10 uT rms per amp), so search positions, tilts and turns for the best residual at a fixed power budget and publish the yield-versus-coil-power Pareto front.

## Engineering quality (twin)

Twin engineering-quality audit, read-only. Nothing in either repository was modified; every experiment ran from the session scratchpad on at most 2 threads. The full test suite was not run and the Docker image was not built.

What is sound: CI on main is green (2,756 passed, 31 skipped, 93.1% line coverage at a24b08a), the README test count matches it, the four SHA-pinned actions match their tags, and security basics hold (weights_only loads, safe YAML, no pickle, API-key auth returns 401/401/200 as intended). ONNX export works for all three controllers at batch 1 and 4.

What green CI hides:
- Every documented `--arch` CLI invocation crashes, and a unit test pins that bug.
- The suite has little power on magnitudes. Four tests execute no assertion, two always skip, the "physics regression vs papers" tests are identities or `> 1` checks, and 6 of 14 in-memory output-scaling mutants of headline quantities survive their own modules' tests.
- Headline numbers are not regression-pinned, which is how ten "Not traced" rows reached RESULTS.md. I traced the largest (2D yields 1.5% to 93%) to one line pair in commit cea1793, and found that two hardware-repo reference maps were generated by the pre-fix model.
- The twin uses three non-equivalent masing criteria. One double-counts broadening (C = C0·gain_budget²) and none includes spin-cavity detuning, so a uniform 0 T field reports `masing: true`. Under one consistent criterion the 76/20/4% 3D yields become 100/100/100% with per-unit tuning or 34/16/6% with a fixed cavity.
- `serve`, Docker and two scripts have defects that the docs describe instead of fixing.
- Versioning is incoherent: GitHub release v1.0.0, package 0.1.0, changelog untouched since June.

Limits of this audit: the mutation probe ran each mutant only against its own module's test files; the `torch>=2.0` lower-bound claim comes from API history, not a test; one CLI check was blocked by the permission classifier because it could have started a real training run, so I verified the same argparse behaviour with the train command mocked. Reusable probe scripts are in scratch:tools (scan_tests.py, vacuous.py) and scratch:engq/mut (engq_mut_plugin.py).

| # | Severity | Kind | Finding |
|---|---|---|---|
| 1 | high | bug | `--arch` crashes every CLI command (train, evaluate, demo, export); a unit test pins the bug |
| 2 | high | physics-error | Masing metric ignores spin-cavity detuning: a uniform 0 T field reports masing, and the default 50 mT / 1.470 GHz pair is 8.5 cavity linewidths off resonance |
| 3 | high | physics-error | Three non-equivalent masing criteria; the environment's cooperativity double-counts inhomogeneous broadening (C = C0 x gain_budget^2) |
| 4 | high | missing-test | Headline results are not regression-pinned: ten 'Not traced' changes in RESULTS.md; the largest traces to one line pair in commit cea1793 |
| 5 | high | bug | `serve` cannot load any non-default checkpoint, reports `model_loaded: true` with random weights, and the API tests depend on the developer's ./checkpoints |
| 6 | medium | missing-test | Four tests execute no assertion and two always skip; they hide a non-masing 'above threshold' run and a limit-cycling gain lock |
| 7 | medium | missing-test | 'Physics regression vs published papers' tests are identities or `> 1` checks; 6 of 14 output-scaling mutants survive |
| 8 | medium | bug | `steady_state_photons` is 27 orders of magnitude below the analytic value under the default Maxwell-Bloch window |
| 9 | medium | bug | `/shim` accepts physically impossible fields and returns saturated currents with HTTP 200; `/docs` is blocked by the server's own CSP; a non-ASCII API key gives 500 |
| 10 | medium | bug | REINFORCE script applies zero gradient to the policy and ignores `--config`; PPO pairs clipped actions with unclipped log-probs |
| 11 | medium | bug | `scripts/real_3d_shimming_study.py` crashes in its cavity section; the crash is documented in RESULTS.md instead of fixed |
| 12 | medium | inconsistency | Two calibration reference maps were generated by the twin's pre-fix (non-harmonic) Halbach model and no longer match the twin |
| 13 | medium | infra | `docker compose up` crash-loops unless NV_MASER_API_KEY is exported; the image carries about 2.6 GB of unused CUDA wheels and is never built in CI |
| 14 | medium | infra | CI is weaker than the local tooling and blind to upcoming breakage: lint flags differ from pyproject, end-of-life Python 3.10 is tested but 3.13/3.14 are not, no lockfile or scheduled run |
| 15 | medium | docs | Version and changelog are incoherent: GitHub release v1.0.0, package 0.1.0, API '1.0.0', changelog frozen since June with placeholder dates |
| 16 | medium | inconsistency | Configuration surface has dead and misleading parts: default.yaml is never loaded and disagrees with the code, YAML `device` is overridden, the dataset cache is never read, `loss_type: physics` does not change gradients |
| 17 | low | docs | Docs and ADRs describe features the code does not have (LSTM temporal memory, exact squeezing formula 'too hard', stale deferred-items table); 5 broken links |

### Engineering quality 1: `--arch` crashes every CLI command (train, evaluate, demo, export); a unit test pins the bug

- **Severity:** high. **Kind:** bug. **Effort:** S. **Confidence:** high (reproduced end to end).
- **Files:** `twin:src/nv_maser/main.py`, `twin:src/nv_maser/model/controller.py`, `twin:src/nv_maser/config.py`, `twin:tests/test_main.py`, `twin:README.md`, `twin:CONTRIBUTING.md`

**Evidence.** main.py:240 assigns the raw argparse string: `config.model.architecture = args.arch  # type: ignore[assignment]`. StrictModel (config.py:25) has no validate_assignment, so the field becomes a plain str. controller.py:227 then calls `model_cfg.architecture.value`.

Reproduced from a scratch working directory: `python -m nv_maser --device cpu --arch mlp --epochs 1 --samples 16 train`, the same with `--arch lstm`, `--arch cnn evaluate` and `--arch mlp export` all end in `AttributeError: 'str' object has no attribute 'value'`.

README.md:52 and :74 and CONTRIBUTING.md:176 document these commands. The bug dates from the initial commit 33d47a4 and is in tag v1.0.0. tests/test_main.py:172-176 mocks cmd_train and accepts either type, with the comment "After CLI assignment, architecture is a plain string (not enum)".

**Proposed fix.** Assign `ModelArchitecture(args.arch)`. Set `validate_assignment=True` on StrictModel and delete the type-ignore. Replace the mocked test with a subprocess test that runs `--arch {cnn,mlp,lstm} --epochs 1 --samples 32 train` in tmp_path and checks the `meta.arch` of the saved checkpoint.

### Engineering quality 2: Masing metric ignores spin-cavity detuning: a uniform 0 T field reports masing, and the default 50 mT / 1.470 GHz pair is 8.5 cavity linewidths off resonance

- **Severity:** high. **Kind:** physics-error. **Effort:** M. **Confidence:** high for the code behaviour; medium-high for the exact threshold formula (linewidth convention changes the numbers, not the conclusion).
- **Files:** `twin:src/nv_maser/physics/maser_gain.py`, `twin:src/nv_maser/config.py`, `twin:src/nv_maser/api/server.py`, `twin:src/nv_maser/model/lstsq_baseline.py`, `twin:scripts/real_3d_shimming_study.py`, `twin:tests/test_physics_regression.py`, `twin:tests/test_halbach_3d.py`

**Evidence.** compute_maser_metrics (maser_gain.py:79-121) computes transition_freq_mean_ghz but never compares it with maser_config.cavity_frequency_ghz. The least-squares shimmer mean-centres the field (lstsq_baseline.py:32, :62) and the yield loops count only the standard deviation (real_3d_shimming_study.py:78-96).

Computed with FieldEnvironment.compute_uniformity_metric on perfectly uniform fields:
- 0 mT, 40 mT, 50 mT, 50.1 mT and 51 mT all return cooperativity 6.56-6.57, masing True, SNR 82.5 dB.
- Their spin transition is detuned from the 1.470 GHz cavity by 1400, 279, 1.25, 4.1 and 29 MHz. The cavity linewidth at Q = 10,000 is 147 kHz.

At the nominal 50.000 mT, nu- = 2.87 - 28.025 x 0.05 = 1.46875 GHz, which is 1.25 MHz from the default cavity (config.py:361-367). The standard detuned threshold C > 1 + (2*delta/(kappa_c + kappa_s))^2 then needs C > 29.9; the model has 6.56.

For the 50 precision 3D builds behind the README's 76%, mean B0 after shimming spreads by sigma = 60 uT (up to 176 uT from resonance), about 11 cavity linewidths.

Tests allow all of this. test_physics_regression.py:393-399 accepts a 0.5% mismatch (7.3 MHz, 50 linewidths). test_halbach_3d.py:39 accepts +/-1 mT. A mutant that scales the 3D magnet field by 1.01 (+500 uT) passes test_halbach_3d.py and test_magpylib_adapter.py.

**Proposed fix.** Apply a detuning factor in the cooperativity path, C_eff = C / (1 + (2*delta/(kappa_c + Gamma_eff))^2), with delta taken from the mean transition frequency. Model the tuning actuator explicitly (cavity tuning range or a uniform B0 trim coil, plus the NdFeB temperature coefficient of about -0.1%/K) and report yield against tuning range. Derive the default cavity frequency from D - gamma_e*B0 instead of typing 1.47. Add tests at delta = 0, kappa/2 and 10*kappa.

### Engineering quality 3: Three non-equivalent masing criteria; the environment's cooperativity double-counts inhomogeneous broadening (C = C0 x gain_budget^2)

- **Severity:** high. **Kind:** physics-error. **Effort:** M. **Confidence:** high that the code computes C0*gb^2 (matches to 0.1%); medium-high that single counting is the correct physics.
- **Files:** `twin:src/nv_maser/physics/environment.py`, `twin:src/nv_maser/physics/cavity.py`, `twin:src/nv_maser/physics/maser_gain.py`, `twin:src/nv_maser/api/server.py`, `twin:docs/RESULTS.md`, `twin:README.md`

**Evidence.** environment.py:343-347 passes both gain_budget and the broadened linewidth Gamma_eff to compute_full_threshold. gain_budget scales N_eff (cavity.py:206-211) and Gamma_eff is used as the spin linewidth (cavity.py:239-240), so the same broadening is applied twice.

Measured on Gaussian fields around 50 mT (C0 = 6.560 for a uniform field):
| sigma_B | gain_budget | twin C | C0*gb | C0*gb^2 |
|---|---|---|---|---|
| 2 uT | 0.849 | 4.740 | 5.572 | 4.733 |
| 5 uT | 0.691 | 3.139 | 4.535 | 3.135 |
| 11.36 uT | 0.500 | 1.640 | 3.277 | 1.637 |
| 20 uT | 0.365 | 0.873 | 2.392 | 0.872 |
| 40 uT | 0.226 | 0.335 | 1.482 | 0.335 |

The criteria in use are: std <= 11.36 uT from min_gain_budget = 0.5 (maser_gain.py:120, :124-142; README and RESULTS yields, closed-loop masing fraction); cooperativity > 1 (cavity.py:177; the API at server.py:236); and Q_m < Q_L (real_3d_shimming_study.py:255).

For the same 50 shimmed 3D builds per tier (precision / standard / budget), default idealised cavity:
- Reported, std <= 11.36 uT: 76 / 20 / 4%
- As coded, C0*gb^2 > 1, no detuning: 100 / 56 / 32%
- Single-counted, C0*gb > 1, tuned per unit: 100 / 100 / 100%
- Single-counted with detuning against a fixed 1.470 GHz cavity: 34 / 16 / 6%

No test catches the double application: TestCooperativityScaling varies gain_budget or linewidth, never both.

**Proposed fix.** Use one function, for example masing_margin(sigma_B, mean_B, cavity), everywhere. Count broadening once: either N_eff*gb with the homogeneous linewidth, or full N_eff with Gamma_eff. Derive the sigma_B limit from C for the cavity in use instead of a fixed min_gain_budget. Regenerate the README and RESULTS yields with the criterion stated. Add a test that C/C0 equals gb, not gb^2.

### Engineering quality 4: Headline results are not regression-pinned: ten 'Not traced' changes in RESULTS.md; the largest traces to one line pair in commit cea1793

- **Severity:** high. **Kind:** missing-test. **Effort:** M. **Confidence:** high (both tables reproduced exactly).
- **Files:** `twin:docs/RESULTS.md`, `twin:src/nv_maser/physics/halbach.py`, `twin:CHANGELOG.md`, `twin:scripts/halbach_tolerance_study.py`

**Evidence.** RESULTS.md:224-232 lists changed figures with the reason "Not traced". They include the 2D yields (8 segments: 1.5/0/0% became 93/48.5/29.5%), which reversed the conclusion still printed in CHANGELOG.md:23-25 that an 8-segment magnet cannot be shimmed into range.

I re-ran the study loop (200 realisations per cell, 4 s) with only halbach.py:221-227 reverted from cos((n-1)*theta) to cos(n*theta):
- Reverted: 8 seg 1.5/0/0, 16 seg 61.5/5.5/2.5, 24 seg 82/15/5.5. This is the old table.
- Current code: 93/48.5/29.5, 100/99/89, 100/100/96.5. This is the new table.
So commit cea1793's change to a harmonic field form is the whole cause: the old r^(n-1)*cos(n*theta) terms were outside the shim coils' span.

A grep of tests/ finds none of the headline figures 8.39, 0.274, 6947, 30.78, 20.17, 13.74, 61.2, 74.05 or 5270. The other nine "Not traced" rows remain untraced.

**Proposed fix.** Record the cause in RESULTS.md and correct the CHANGELOG entry. Add scripts/reproduce_results.py that writes results.json with seed, git SHA and package versions. Pin a quick subset in a test with tolerances, and generate the RESULTS tables from the JSON so they cannot drift.

### Engineering quality 5: `serve` cannot load any non-default checkpoint, reports `model_loaded: true` with random weights, and the API tests depend on the developer's ./checkpoints

- **Severity:** high. **Kind:** bug. **Effort:** S. **Confidence:** high (startup failure reproduced).
- **Files:** `twin:src/nv_maser/api/server.py`, `twin:src/nv_maser/main.py`, `twin:src/nv_maser/model/training.py`, `twin:tests/test_api.py`, `twin:docs/ARCHITECTURE.md`, `twin:scripts/run_sweep.py`

**Evidence.** server.py:101-103 builds SimConfig() whatever `--config` or `--arch` say (main.py:266-274). Training saves `meta` with arch, grid_size and num_coils (training.py:250-256) but the server never reads it.

Reproduced: with an LSTM, 16-coil best.pt in the working directory, startup fails with `RuntimeError: Error(s) in loading state_dict for CNNController`. The README's own "Change the settings" example (lstm, 16 coils) leads there, and scripts/run_sweep.py leaves its last combination (lstm) in checkpoints/best.pt.

With no checkpoint, /health returns model_loaded true (server.py:266) and /shim answers 200 with currents from random weights. ARCHITECTURE.md:318-320 and README.md:50 document both behaviours instead of fixing them.

tests/test_api.py:44-47 asserts model_loaded is True, and the module-scoped client (:28-31) loads whatever ./checkpoints/best.pt exists, so a locally trained non-default model breaks all 26 API tests at fixture setup.

**Proposed fix.** Build the model from the checkpoint's meta, or from NV_MASER_CONFIG and NV_MASER_CHECKPOINT environment variables that `serve` sets. Add checkpoint_loaded and checkpoint_sha256 to /health. Make /shim return 503 unless a checkpoint loaded or NV_MASER_ALLOW_UNTRAINED=1. Run the API tests from tmp_path.

### Engineering quality 6: Four tests execute no assertion and two always skip; they hide a non-masing 'above threshold' run and a limit-cycling gain lock

- **Severity:** medium. **Kind:** missing-test. **Effort:** S. **Confidence:** high (line coverage and trajectories measured).
- **Files:** `twin:tests/test_spectral_maxwell_bloch.py`, `twin:tests/test_gain_lock.py`, `twin:tests/test_amplifier.py`

**Evidence.** I measured line coverage of the test files for the 26 tests whose asserts all sit under an `if`. No assert line runs in:
- test_spectral_maxwell_bloch.py::test_spectral_hole_develops (196-212)
- test_spectral_maxwell_bloch.py::test_off_resonance_preserved (214-233)
- test_gain_lock.py::test_locked_at_step_is_first_locked (480-496)
- test_gain_lock.py::test_lock_time_t1_units_finite_when_locked (585-599)

What they hide:
- Spectral fixture (default config, 8.65 MHz linewidth): photon number decays from 1.0e-12 to 3.7e-22 and the inversion profile changes by 1.8e-28, yet cooperativity is reported as 5.14. test_above_threshold_photons (167-179, "maser should produce photons") passes on `> 0`.
- Gain lock with kp = 0.2, ki = 100: it never locks. C swings between 0.08 and 4.83 and the pump between 1 and 204 mW, changing sign on 199 of 200 steps. This is the "far-from-threshold stability" item that ADR-032 lists as open.

test_amplifier.py:374-387 and :511-525 call pytest.skip on every run (confirmed in the CI log). The first is the only test of the -999 dBm below-threshold branch.

**Proposed fix.** Remove the `if` guards and assert the precondition instead. Choose fixtures that do mase, or assert that this one does not. Give the two skipped tests configurations that meet their premise. Add a conftest hook that fails any test whose body ran zero assertions. Add an anti-windup or gain-scheduling test for the lock.

### Engineering quality 7: 'Physics regression vs published papers' tests are identities or `> 1` checks; 6 of 14 output-scaling mutants survive

- **Severity:** medium. **Kind:** missing-test. **Effort:** M. **Confidence:** high for the cited assertions and computed values; medium for the survivor list as a whole-suite result.
- **Files:** `twin:tests/test_physics_regression.py`, `twin:docs/RESULTS.md`, `twin:tests/test_maxwell_bloch.py`, `twin:tests/test_cavity_geometry.py`, `twin:tests/test_halbach_3d.py`

**Evidence.** RESULTS.md:182 says these tests check that the models reproduce values from the four source papers. In the code:
- test_physics_regression.py:70-77 derives the loop gain from Wang's two Q values, then checks that Q0/(1-G) returns them. It is a round trip.
- :736-749 cites the published C = 14.6 but asserts `> 1.0`. The model gives 107.4, with g_ens/2pi = 2.00 MHz against the published 4.53 MHz and N_total 3.96e15 against 9e12.
- :651 asserts more than 1e-6 photons where the run gives 1.4e13.
- test_maxwell_bloch.py:302 allows a ratio of 0.5 to 2.0 where the achieved agreement is 0.004%.
- test_cavity_geometry.py:15 is named `..._achieves_q_over_10k` and asserts `> 6_000` (:24), at a 17.0 mm shield that no preset uses (:21).

An AST scan of 2,783 test functions finds 187 that assert only isinstance, isfinite, hasattr or is-not-None, and 6 with no assertion.

Mutation probe, applied in memory, each mutant run against its own module's test files only:
- Survived: N_eff x1.2 (181 tests pass), analytic steady-state power x1.4, 3D coil influence x0.7, 3D magnet field x1.01, cavity Q0 x1.5 (6,947 to 10,420, past the hardware target), mode volume x1.5.
- Killed: masing tolerance x1.2, noise temperature x1.2, cavity frequency x1.02, shield attenuation x0.8, magnetic Q x1.3, homogeneous linewidth x1.2, effective Q x1.1, absorbed power x1.1.
Tests in other files might kill some survivors; the full suite was not run.

**Proposed fix.** Pin model outputs against the published numbers with stated tolerances, or mark the mismatch xfail(strict). Tighten windows to about 10x the achieved agreement. Add golden-value tests for coil mT/A, cavity Q, volume and frequency, and B0. Run mutmut or cosmic-ray on physics/ nightly and track the score. Reword RESULTS.md:182 until then.

### Engineering quality 8: `steady_state_photons` is 27 orders of magnitude below the analytic value under the default Maxwell-Bloch window

- **Severity:** medium. **Kind:** bug. **Effort:** S. **Confidence:** high (both regimes computed).
- **Files:** `twin:src/nv_maser/physics/maxwell_bloch.py`, `twin:src/nv_maser/config.py`, `twin:src/nv_maser/physics/environment.py`

**Evidence.** MaxwellBlochConfig.t_max_us defaults to 100 us (config.py:988), while the inversion refills at 1/T1 = 200 per second (T1 = 5 ms). maxwell_bloch.py:241-244 averages the last 10% of whatever window it is given and calls it steady state.

With `maxwell_bloch.enable = True` and an otherwise default SimConfig, compute_uniformity_metric returns in one report (environment.py:369-383):
- mb_steady_state_photons = 1.35e-18
- mb_output_power_w = 6.1e-37 W
- mb_analytical_power_w = 3.3e-9 W, which is 7.3e9 photons
- cooperativity = 6.56

The trace shows one burst to 1.7e13 photons that leaves the inversion negative, then decay. At t_max = 50 ms the same solver gives 5.4494e9 photons against the analytic 5.4493e9, in 1.1 s. The repo's own test comment says about 20 x T1 is needed.

**Proposed fix.** Integrate until converged (relative change of the mean photon number across successive windows below a tolerance, or at least 10 x T1). Otherwise return NaN with converged=False. Use a stiff solver such as LSODA or Radau. Do not label a non-converged average as steady state.

### Engineering quality 9: `/shim` accepts physically impossible fields and returns saturated currents with HTTP 200; `/docs` is blocked by the server's own CSP; a non-ASCII API key gives 500

- **Severity:** medium. **Kind:** bug. **Effort:** S. **Confidence:** high (each case run).
- **Files:** `twin:src/nv_maser/api/server.py`, `twin:tests/test_api.py`

**Evidence.** Measured with TestClient:
- Alternating +/-1e30 T: HTTP 200 with currents [-1, 1, 1, 1, -1, -1, 1, -1] A and null variances.
- A map sent in microtesla (values near 5e4): HTTP 200.
- Booleans: accepted as 1.0 T.
- All-zero field: HTTP 200 with snr_db 71.4.
Only shape and finiteness are checked (server.py:282-304).

improvement_factor floors the corrected variance at 1e-12 T^2, which is (1 uT)^2 (server.py:328-330). A correction from 5 uT to 0.1 uT therefore reports 25x instead of 2,500x, in exactly the range that matters for masing.

`X-API-Key: k/xe9y` returns 500, because secrets.compare_digest rejects non-ASCII str (server.py:153).

GET /docs and /redoc return pages that load scripts and CSS from cdn.jsdelivr.net under the header `default-src 'self'; script-src 'self' 'unsafe-inline'` (server.py:209-211), so a browser blocks them.

tests/test_api.py has no 401, 413 or accepted-key test. The behaviour itself is right: 401 with no key, 401 with a wrong key, 200 with the right key, 413 at 1.5 MB.

**Proposed fix.** Reject fields outside a configurable bound around b0 (for example 20%) with a 422 that names the expected unit. Use strict floats. Scale the variance floor to float32 resolution (about 1e-17 T^2) or return null. Compare bytes in compare_digest. Exempt /docs and /redoc from the CSP or self-host their assets. Add auth and size-limit tests.

### Engineering quality 10: REINFORCE script applies zero gradient to the policy and ignores `--config`; PPO pairs clipped actions with unclipped log-probs

- **Severity:** medium. **Kind:** bug. **Effort:** S. **Confidence:** high (gradients and ratios measured).
- **Files:** `twin:scripts/train_rl.py`, `twin:tests/test_rl_train.py`, `twin:tests/test_cli.py`, `twin:src/nv_maser/rl/ppo.py`

**Evidence.** REINFORCE (scripts/train_rl.py):
- Lines 67-69 draw `dist.rsample()` and take `dist.log_prob` of the same sample, so the mean cancels out of the log-prob.
- After one 10-step episode, the gradient norm over all 16 base-controller tensors is exactly 0.0, and the log_std gradient is about 1e-6. With `dist.sample()` the same loss gives a norm of 35.0.
- The script never saves the policy.
- `--config` is parsed (213-225) but train() builds ShimmingEnv() with defaults, and `args.arch` always has a default (227), so the YAML changes nothing.
- tests/test_rl_train.py:50-66 checks only that a dict comes back. tests/test_cli.py:80-98, described as "honours --config", checks only the exit code.

PPO (src/nv_maser/rl/ppo.py):
- The buffer stores the clamped action (128-130, 317-325) with the log-prob of the unclamped sample. update() then re-evaluates the clamped action (412-415).
- On a fresh 256-step rollout, 12.9% of samples have a clipped coil. Their importance ratio before any update is 1.003 to 11.96 (median 2.10) instead of 1. Unclipped samples give 1.000000 within 3e-6.
- This biases the update against saturated actions, which this task needs.

**Proposed fix.** In REINFORCE use `.sample()` (or detach the sample), pass the merged config into ShimmingEnv, and save a checkpoint. Test that parameters change and that return improves on a toy task. In PPO store the raw action and clamp only at env.step, or use a tanh-squashed Gaussian with the log-determinant term. Add a test that the ratio is 1 on the first epoch.

### Engineering quality 11: `scripts/real_3d_shimming_study.py` crashes in its cavity section; the crash is documented in RESULTS.md instead of fixed

- **Severity:** medium. **Kind:** bug. **Effort:** S. **Confidence:** high (reproduced).
- **Files:** `twin:src/nv_maser/physics/cavity_geometry.py`, `twin:scripts/real_3d_shimming_study.py`, `twin:docs/RESULTS.md`, `twin:tests/test_cavity_geometry.py`, `twin:notebooks/colab_3d_gpu_benchmark.ipynb`

**Evidence.** tune_dielectric_radius defaults r_shield_mm to 15.0 (cavity_geometry.py:434) and passes it to from_preset (438-440). The TiO2 preset puck is 15.45 mm, so __post_init__ raises "Must satisfy 0 < r_diel_mm < r_shield_mm" (126-127) before any tuning starts.

Reproduced: `tune_dielectric_radius(1.470, material="TiO2", h_diel_mm=16.0)` raises. With r_shield_mm=16.5 it returns r = 15.226 mm, 1.4700 GHz, Q0 = 7,008.

The script calls it without r_shield (real_3d_shimming_study.py:238), so its sections 4 and 5 never run (296-301). RESULTS.md:95-96 notes the crash. tests/test_cavity_geometry.py:21 only ever calls the function with r_shield_mm=17.0. The Colab notebook runs this script.

**Proposed fix.** Default r_shield_mm and h_shield_mm to None and take the preset's values. Build the base config without validating the untuned radius. Add `--realizations` to the script and a CI smoke job that runs every script with a small N.

### Engineering quality 12: Two calibration reference maps were generated by the twin's pre-fix (non-harmonic) Halbach model and no longer match the twin

- **Severity:** medium. **Kind:** inconsistency. **Effort:** S. **Confidence:** high (bit-exact reproduction with the old form).
- **Files:** `hardware:calibration/halbach_16seg_precision_ref.npz`, `hardware:calibration/halbach_24seg_precision_ref.npz`, `hardware:calibration/README.md`, `twin:src/nv_maser/calibration/field_map.py`

**Evidence.** Regenerating with the current twin (0.5% / 0.5 deg / 0.02 mm, seed 42):
- 16 segments: 2870.3 ppm against the stored 3356.0 ppm; RMS residual 2562 ppm; correlation -0.17.
- 24 segments: 2343.6 ppm against the stored 2740.1 ppm; RMS residual 2092 ppm; correlation -0.17.

Regenerating with the pre-cea1793 cos(n*theta) form reproduces both stored maps exactly (residual 0.000 ppm, r = 1.0000). That form does not satisfy Laplace's equation, which is why the twin replaced it.

calibration/README.md:12-13 still quotes the old 61.5% and 82.0% yields, and :24 uses the 16-segment file as the comparison target for the first measured magnet.

FieldMap archives carry no provenance: save_field_map (field_map.py:154-165) writes no twin version, commit, config hash or seed, and the timestamp is empty in all four files.

The 3D map halbach_16seg_split_3d_50mt_ref.npz does match the current twin (maximum difference 0.000 uT).

**Proposed fix.** Regenerate both maps and update the README rows. Add twin_version, git_sha, config_sha256 and seed to save_field_map. Add a contract test: twin CI checks out the hardware repo and asserts a compare_maps residual under 1 ppm for every simulation-sourced map.

### Engineering quality 13: `docker compose up` crash-loops unless NV_MASER_API_KEY is exported; the image carries about 2.6 GB of unused CUDA wheels and is never built in CI

- **Severity:** medium. **Kind:** infra. **Effort:** S. **Confidence:** high for the crash loop (compose rendering and import both verified); medium for the image size.
- **Files:** `twin:docker-compose.yml`, `twin:Dockerfile`, `twin:src/nv_maser/api/server.py`, `twin:CONTRIBUTING.md`

**Evidence.** `docker compose config` with the variable unset renders `NV_MASER_API_KEY: ""` (docker-compose.yml:11) and prints a warning. server.py:139-144 raises RuntimeError on an empty key at import (reproduced), and `restart: unless-stopped` (:12) restarts the container indefinitely. CONTRIBUTING.md:172 says only `docker compose up`.

Dockerfile:6 runs `pip install -e ".[api]"`, which on Linux pulls the default torch build. The CI log for the same kind of install shows 3,403 MB of wheels, of which 2,585 MB are nvidia*, cuda* and triton. The service is capped at 2 CPUs and 2 GB.

Also in CONTRIBUTING.md: the in-container training command at :175-176 uses `--arch`, which crashes (first finding), and :179 says the mount persists weights while compose mounts it read-only (:8). The compose `version` key (:1) is obsolete.

No CI job builds the image. I did not build it either; the size figure is inferred from the CI wheel list.

**Proposed fix.** Use `NV_MASER_API_KEY: ${NV_MASER_API_KEY:?set a key; the container binds 0.0.0.0}`. Install torch from the CPU wheel index before the package. Move sigpy and magpylib to extras so the API image does not need numba and plotly. Add a CI job that builds the image, starts it, and probes /health and one /shim call.

### Engineering quality 14: CI is weaker than the local tooling and blind to upcoming breakage: lint flags differ from pyproject, end-of-life Python 3.10 is tested but 3.13/3.14 are not, no lockfile or scheduled run

- **Severity:** medium. **Kind:** infra. **Effort:** M. **Confidence:** high, except the torch 2.0-2.4 keyword claim (medium).
- **Files:** `twin:.github/workflows/ci.yml`, `twin:pyproject.toml`, `twin:Makefile`, `twin:.pre-commit-config.yaml`, `twin:tests/test_mixer_nonlinearity.py`, `twin:tests/test_sensitivity.py`, `twin:src/nv_maser/export/onnx_export.py`

**Evidence.** Lint:
- ci.yml:28 runs `--select E,F,W --ignore E501`; pyproject.toml:50 selects E,F,W,I. The pyproject form, which `make lint` uses (Makefile:23), fails on main with 4 I001 errors.
- `ruff format --check` would rewrite 177 of 190 files, and .pre-commit-config.yaml:5-12 installs that hook, pinned at ruff v0.4.4. CI installs ruff unpinned.

Versions:
- Matrix is 3.10-3.12 (ci.yml:36). Python 3.10 reached end of life in October 2026; the development venv is 3.13.17.
- All dependencies are lower bounds only (pyproject.toml:9-17). There is no lockfile and no scheduled run.
- The last CI log already warns of two future breaks: PytestRemovedIn10Warning for three class-scoped fixtures (tests/test_mixer_nonlinearity.py:343, :415; tests/test_sensitivity.py:441), and torch's notice that the legacy TorchScript ONNX exporter will be removed (onnx_export.py:67-80, `dynamo=False`).
- `torch>=2.0` is declared, but the `dynamo` keyword did not exist before torch 2.5 as far as I know. I did not test an old torch.

Coverage and scope:
- MRzeroCore is in no extra, so 28 tests of a 513-line adapter never run in CI.
- `--cov-fail-under=80` (ci.yml:59) sits 13 points under the measured 93.1%.
- No type checker runs. The `# type: ignore[assignment]` on main.py:240 is the exact line behind the `--arch` crash.

Cost and governance:
- About half of each 5.5-minute job is setup: 38 s cache restore plus 123 s pip install, mostly 2.6 GB of GPU wheels and the full jupyter stack from the `dev` extra.
- `main` has no branch protection or rulesets, and there is no Dependabot config for the SHA-pinned actions.

**Proposed fix.** Have CI call `make lint`. Run `ruff format` once or drop the hook, and pin one ruff version in both places. Use a 3.11-3.14 matrix. Install CPU torch. Split `dev` into `test` and `notebook`. Add an `mri` extra with MRzeroCore and one job that installs it. Commit a lockfile, add a lowest-direct-versions job and a weekly scheduled run. Set `filterwarnings = error` with explicit ignores. Raise the coverage gate to 90. Add mypy, starting with config.py, main.py and api/. Require the CI check on main.

### Engineering quality 15: Version and changelog are incoherent: GitHub release v1.0.0, package 0.1.0, API '1.0.0', changelog frozen since June with placeholder dates

- **Severity:** medium. **Kind:** docs. **Effort:** S. **Confidence:** high.
- **Files:** `twin:pyproject.toml`, `twin:src/nv_maser/__init__.py`, `twin:src/nv_maser/api/server.py`, `twin:CHANGELOG.md`

**Evidence.** - `gh release list` shows v1.0.0 (tag f2d47e7, published 2026-12-10). pyproject.toml:3 and __init__.py:3 say 0.1.0, and CI installs `nv-maser-twin-0.1.0`. server.py:129 and :490 hard-code "1.0.0".
- CHANGELOG.md has no 1.0.0 section. Its newest release heading is `[0.7.0] - 2025-07-XX` (:566), eight months before the repository's first commit (2026-03-14). The file was last touched on 2026-06-12 (d649f7f).
- The 10 commits since the tag have no entry. They include the 3D magnet model, the dielectric cavity solver, the collective Maxwell-Bloch fix, ADR-033/034, and the coil move that took the headline 3D yield from 98% to 76%.
- `[Unreleased]` (:23-25) still states that an 8-segment magnet cannot be shimmed into range.
- The release notes say "161 test files"; the tag contains 80.

**Proposed fix.** Single-source the version (setuptools-scm, or `dynamic` from __version__) and have the API read importlib.metadata. Write a `[1.0.0]` section and a new section for the physics changes; because headline results moved, cut that as a new minor or major release. Correct the release notes. Add a tag-triggered release workflow (wheel, sdist, CPU image) and a CITATION.cff.

### Engineering quality 16: Configuration surface has dead and misleading parts: default.yaml is never loaded and disagrees with the code, YAML `device` is overridden, the dataset cache is never read, `loss_type: physics` does not change gradients

- **Severity:** medium. **Kind:** inconsistency. **Effort:** M. **Confidence:** high.
- **Files:** `twin:config/default.yaml`, `twin:src/nv_maser/main.py`, `twin:src/nv_maser/config.py`, `twin:src/nv_maser/model/training.py`, `twin:src/nv_maser/data/dataset.py`, `twin:experiments/runs.db`, `twin:docs/ARCHITECTURE.md`

**Evidence.** config/default.yaml:
- Nothing in src/, tests/ or scripts/ references it, yet CONTRIBUTING.md:185 says the simulation is "fully driven" by it.
- It sets disturbance.seed and halbach.seed to 42 (:23, :41) where the code default is None, so runs with and without the file differ in reproducibility. It omits 7 config sections.
- Its header (:2) shows `python -m nv_maser train --config ...`, which argparse rejects with exit code 2 (checked with the train command mocked).

CLI and validation:
- main.py:238 overwrites a YAML `device` with the CLI default: `device: cpu` becomes 'auto'. tests/test_main.py:210 works around this.
- An empty or comment-only YAML raises AttributeError (main.py:28).
- Accepted without error: grid.size 0 and -4, batch_size 0, val_split 1.5, b0_tesla -1, device 'gpu0', activation 'relu6x', loss_type 'phys', and lr_scheduler 'cosin', which silently disables the scheduler (training.py:77-85).

Dead features:
- `python -m nv_maser dataset` and `make dataset` (README.md:77) write a cache that only the CLI and scripts/build_dataset.py touch. Trainer.generate_dataset regenerates unseeded data on every run (training.py:87-115).
- `loss_type: physics` is described as adding penalty terms (config.py:662-678), but training.py:141-159 only logs them. ARCHITECTURE.md:44, :92 and :137 still call loss.py physics-informed.
- experiments/runs.db is a tracked binary (7 runs from March 2026) that every `train` rewrites; experiments/ and dataset_cache/ are not git-ignored.

**Proposed fix.** Generate default.yaml from SimConfig and assert round-trip equality in a test, or delete the file. Apply CLI flags only when given. Treat an empty YAML as {}. Use Literal or enum types and gt/ge bounds. Have the Trainer call build_dataset with a seed. Implement the physics loss or remove the option. Untrack runs.db and ignore experiments/ and dataset_cache/.

### Engineering quality 17: Docs and ADRs describe features the code does not have (LSTM temporal memory, exact squeezing formula 'too hard', stale deferred-items table); 5 broken links

- **Severity:** low. **Kind:** docs. **Effort:** S. **Confidence:** high (the squeezing comparison was computed; its downstream effect on feasibility claims was not assessed).
- **Files:** `twin:docs/adr/ADR-004-temporal-controller-lstm.md`, `twin:src/nv_maser/model/controller.py`, `twin:docs/adr/ADR-031-deferred-items-batch1.md`, `twin:src/nv_maser/physics/squeezing_dynamics.py`, `twin:docs/adr/ADR-032-deferred-items-batch2.md`, `twin:docs/adr/ADR-018-gain-lock-pi-control-loop.md`, `twin:docs/ARCHITECTURE.md`, `twin:CONTRIBUTING.md`, `twin:docs/research/portable-mri-design-review.md`

**Evidence.** - ADR-004 (Accepted) specifies an input of (batch, seq_len, ...) and a hidden state kept across steps (:35, :43). controller.py:207-220 feeds a length-1 sequence and discards the state, so the LSTM controller has no memory.
- ADR-031:38-40 defers the exact Kitagawa-Ueda formula as numerically challenging at N ~ 1e12. A log1p/expm1 evaluation is about 10 lines and gives a minimum of -79.83 dB at N = 1e12, matching the known 0.5*(3/N)^(2/3). The shipped oat_xi2_ideal (squeezing_dynamics.py:329-336) gives -62.39 dB = 1/sqrt(3N): 17.4 dB pessimistic, with the optimum time 7.7e4 times too long. At the default N_eff = 6.25e13 the reported ideal gain (:846-848) is 20.4 dB low. Its docstring states two different optima, (12/N)^(1/4) at :305 and (6/N)^(1/3) at :332.
- ADR-032:106-111 lists "non-barrel magnet" and "B0 shimming (needs field maps)" as open, though the Marble magnet and the reference-map wiring exist, and it attributes items to the wrong ADRs.
- ADR-018:160 quotes a pump power of about 3.57 mW for C = 1.10; the loop now settles at 16.5 mW.
- ARCHITECTURE.md:277 says 24 sub-models, lists 22; the code has 23.
- CONTRIBUTING.md:154 and :161 point to AGENTS.md and docs/session_logs.md, which do not exist, and :36 recommends the `--cov=nv_maser` form that ci.yml:57-58 says under-reports.
- docs/research/portable-mri-design-review.md:13, :16 and :18 have dead anchors.
- README.md:203 says skipped tests need CUDA or MRzeroCore; two skip for neither reason.
- The proton gyromagnetic ratio is defined in 11 modules with three slightly different values; constants.py holds only hbar, k_B and mu0.

**Proposed fix.** Implement sequence input with carried state, or retitle ADR-004 and drop the temporal claims. Implement the exact formula and close the ADR-031 item. Keep one open-items register and update ADR-018's figure. Fix the links and add a link check to CI. Move the gyromagnetic ratios and D to constants.py.

### Capabilities the reviewer proposed

- Reproducible results manifest with a CI gate. One command (`scripts/reproduce_results.py --quick|--full`) regenerates every figure in README and RESULTS into `results/manifest.json` with seed, git SHA, config hash and package versions. A fast subset is pinned in a test with tolerances, a nightly job runs the full set and fails when a number moves without a manifest update, and the RESULTS tables are rendered from the JSON. This would have caught and attributed all ten 'Not traced' changes at the commit that caused them; the 2D yield flip took 4 seconds to trace by hand.
- Cross-repo contract between twin and hardware. The twin exports one machine-readable design file (B0, bore, coil radius and turns, cavity dimensions and frequency, shim matrix) plus provenance-stamped FieldMaps (twin version, commit, config hash, seed). A CI job in each repo checks out the other and verifies that every simulation-sourced reference map regenerates within 1 ppm and that CAD, BOM and firmware constants equal the export. The same job can compile the firmware's shim arithmetic natively (PlatformIO native target) and run it against ClosedLoopSimulator, giving firmware-in-the-loop evidence without hardware. Two stale reference maps and the documented 16.5 mm coil versus 17.5 mm cavity clash are the kind of drift it prevents.
- Measured test strength instead of test count. Add a seeded `tests/conftest.py` with a hook that fails any test which executed zero assertions, nightly mutation testing on `physics/` (mutmut or cosmic-ray) with a tracked score, property-based invariants with hypothesis (analytic limits, monotonicity, energy balance, unit consistency via pint), and flake detection with pytest-randomly and pytest-repeat. The probe in this audit gives the baseline: 6 of 14 output-scaling mutants survived, 4 tests ran no assertion, and one unseeded test had already failed about 1% of the time before PR #3.

## Mechanical design, parts lists and calibration data (hardware)

Scope: nv-maser-hardware-advance cad/, bom/, calibration/, assembly/, docs/, cross-checked against the twin (nv-maser-twin-advance). Read-only; nothing in either repo was touched. All work ran single-threaded from copies in the scratchpad.

What passes: (a) all five generators reproduce their 12 committed .scad/.csv outputs byte-for-byte on Windows; (b) both Halbach segment tables have 2xN rows with theta = 2*phi exactly, correct radius and z; marble_blocks.csv equals the twin's MarbleMagnetConfig; (c) all four .npz files load with allow_pickle=False and match FORMAT.md keys, dtypes, shapes and axes; README uniformities reproduce (1646.4 / 0.0 / 3356.0 / 2740.1 ppm) and the 3D reference map is bit-identical to what the current twin generates; (d) all five BOM CSVs are structurally valid (7 fields, numeric), extended total $5,701.15; (e) magnet masses (32.4 g, 947 g), shim coil R/L (0.32 ohm, 11.7 uH) and Gx efficiency (1.33 mT/m/A at 15 mm) check out.

What does not: the drawings are not yet parts. Rendering every .scad with the installed OpenSCAD nightly and analysing the meshes shows the housing is two unconnected bodies, the imaging-magnet centre pocket and both gradient grooves are sealed internal voids, and the Halbach pockets are blind with a negative inner wall. Three physics-level problems sit underneath: the cavity pucks are sized from a wrong eigen-equation in the twin (an independent validated solver puts them at 1.416 and 1.253 GHz, not 1.470), the Halbach pockets cannot hold standard bars at the 2*phi orientation (46.1 mT and 276 uT std if built as drawn), and neither diamond cut in the sourcing note has an NV axis along the transverse B0. The six items already listed under "Check before you order parts" in the hardware README were confirmed and are not repeated, except where the root cause differs.

Also note: the twin's config/default.yaml, which hardware AGENTS.md:13 calls canonical, still describes a different device (8-segment 7/15 mm ring, 6 mm coils at 5 ohm/100 uH, Q 10,000, 0.5 cm3, 0.6 ppm NV); the values the hardware actually uses live in Python dataclass defaults.

Reusable prototypes written during the audit (scratchpad, not in either repo; may be cleared on reboot): scratch:scripts/te01_fd.py (axisymmetric TE0n eigen-solver), scratch:scripts/te01_post.py (Q and mode volume from the field), scratch:scripts/stl_shells.py (connected bodies and enclosed voids from STL), scratch:scripts/sort_place.py (magnet sort-and-place optimiser), scratch:scripts/yield_check.py (tolerance Monte Carlo), scratch:scripts/stray_check.py (stray field and shield numbers).

| # | Severity | Kind | Finding |
|---|---|---|---|
| 1 | critical | physics-error | Cavity pucks are sized from a wrong TE01-delta eigen-equation: as drawn they resonate near 1.416 GHz (TiO2) and 1.253 GHz (SrTiO3), not 1.470 GHz |
| 2 | critical | bug | Halbach jig cannot be assembled and cannot hold standard bars in the Halbach orientation |
| 3 | high | inconsistency | Stated 76% build yield depends on 0.5 degree magnetisation-angle and 0.02 mm position scatter that the build procedure never controls; sorting on strength alone gives 12-35% |
| 4 | high | inconsistency | Diamond cut, B0 direction and pump port are mutually inconsistent: neither offered plate has an NV axis along the transverse B0, and the laser port faces the side of the puck |
| 5 | high | bug | Probe housing renders as two unconnected bodies with an uncapped maser bay; the stack-up puts the sweet spot 8 mm under the skin and the drawn parts already weigh 1.68 kg |
| 6 | high | physics-error | Shield figures are for a sphere and ignore saturation: at the housing's separation the imaging magnet applies 17-54 mT to a 1 mm mu-metal can that saturates near 14 mT |
| 7 | high | bug | Imaging-magnet jig: the centre-block pocket is a sealed internal void, and nothing is designed to hold block forces of 267-399 N |
| 8 | high | inconsistency | The 4x4 Hall array is specified where the diamond and cavity are, at a pitch smaller than the sensor package, and its assumed accuracy is not reachable with Hall parts |
| 9 | medium | bug | Gradient plate: winding grooves are sealed voids, the Gy and pre-polarisation features are not drawn, and a 0.35 T pre-polarisation coil is not possible in this plate |
| 10 | medium | inconsistency | BOM lines contradict the drawings and the electrical ranges, and the largest assemblies have no BOM |
| 11 | medium | infra | No tests, CI, requirements or single source of numbers; generators hard-code text and write platform-dependent line endings |
| 12 | low | docs | Calibration files are clean and reproducible, but the reference set and the acceptance rule would mislead a first measurement |

### Mechanical design, parts lists and calibration data 1: Cavity pucks are sized from a wrong TE01-delta eigen-equation: as drawn they resonate near 1.416 GHz (TiO2) and 1.253 GHz (SrTiO3), not 1.470 GHz

- **Severity:** critical. **Kind:** physics-error. **Effort:** M. **Confidence:** high (equation error demonstrated three independent ways; exact re-tuned radii assume the preset permittivities).
- **Files:** `twin:src/nv_maser/physics/cavity_geometry.py:11`, `twin:src/nv_maser/physics/cavity_geometry.py:185`, `twin:src/nv_maser/physics/cavity_geometry.py:255-258`, `twin:src/nv_maser/physics/cavity_geometry.py:49-77`, `twin:tests/test_cavity_geometry.py:22-43`, `hardware:cad/cavity/generate_cavity_cad.py:14`, `hardware:cad/cavity/generate_cavity_cad.py:53-55`, `hardware:cad/cavity/generate_cavity_cad.py:83`, `hardware:cad/cavity/generate_cavity_cad.py:95-116`, `hardware:cad/cavity/README.md:6-14`, `hardware:docs/SUBSYSTEMS.md:75-80`, `hardware:README.md:68-69`

**Evidence.** (1) The radial condition coded at line 258 is J0(u)/(u*J1(u)) + [K0(w)+R*I0(w)]/(w*[K1(w)-R*I1(w)]) = 0 with u = k_r*a, w = q*a. Continuity of E_phi and H_z at r = a gives the textbook TE0n condition u*J0(u)/J1(u) + w*[K0(w)+R*I0(w)]/[K1(w)-R*I1(w)] = 0; u and w are on the wrong side. (2) Exactly separable test (dielectric rod spanning the full cavity height, beta = pi/H): an independent finite-volume solve of the exact scalar E_phi equation agrees with the textbook form to 0.007% or better, while the coded form is +3.6% (eps 85, a 15.45, b 16.5), +30.4% (eps 300, a 6.885, b 15) and +29.3% (eps 38). (3) The independent solver reproduces the analytic empty TE011 cavity to -3 ppm in frequency, mode volume 2.1940 vs 2.1939 cm3 and Q 25,877 vs 25,824, and the Kajfez-Guillon fit for isolated eps 38-45 resonators to +0.5..+2.1%, where the twin's solver is +18..+25%. (4) Committed parts: TiO2 r 15.45 / h 16 in R16.5 x H24: twin 1.4589 GHz, independent solve 1.4139 GHz solid and 1.4162 GHz with the drawn 4.4 mm bore (54 MHz low, about 170 loaded linewidths). SrTiO3 r 6.885 / h 10 in R15 x H24: twin 1.4794 GHz, independent 1.2355 solid and 1.2534 GHz with bore (217 MHz low, -14.7%). Mode volume with bore is 2.42 and 0.545 cm3 against the documented 1.96 and 0.32, so the SrTiO3 fill factor is 0.0083, not 0.0142. (5) The bore is drawn at r = 2.2 mm (docstring says 3.2 mm diameter) and is not modelled by the twin: +2.3 MHz for TiO2, +18 MHz for SrTiO3. (6) Every .scad header prints "f0 = 1.4700 GHz" from a literal string, including the legacy part, while SUBSYSTEMS.md lists 1.459 / 1.479. (7) The twin's cavity tests only compare the solver with itself, so nothing could catch this.

**Proposed fix.** Twin: replace line 258 with u*j0a/j1a + w*(k0a + r_term*i0a)/(k1a - r_term*i1a) where u = kr_try*a and w = q*a, and correct both docstrings. Add benchmark tests: full-height rod against the exact case, Kajfez-Guillon cases within 3%, TE011 limit. The corrected separable model is exact for the near-filled TiO2 case but still +2.4% on SrTiO3 (+7% on a flat eps 38 puck), so add an axisymmetric reference solver that also models the bore (prototype is about 60 lines, 3 s per solve) and take final dimensions from it. Re-derived values, bore included: SrTiO3 r_diel about 5.66 mm (h 10, R15 x H24; Q0 about 3250, V_mode 0.39 cm3), or shrink the can to R12 x H20 (26 mm OD) with r_diel about 5.80 mm and Q0 about 3130, which frees 3 mm of radius for the shim former; TiO2 r_diel about 12.87 mm in R16.5 (Q0 about 9100) or 13.53 mm in R16.0 (Q0 about 8000); no TiO2 solution exists in R15 x H24. Hardware: generate_cavity_cad.py should read dimensions and the computed f0 from the solver output instead of literals. Add a tuning element and size it from the solver: -2.2 MHz per 10 um of SrTiO3 radius, -7.3 MHz per +1% eps_r, but only about -1 MHz per +1 mm of lid height, so the lid is not a usable tuner. State SrTiO3 thermal drift in the docs (Curie-Weiss gives roughly +2.8 MHz/K against a 0.69 MHz loaded linewidth).

### Mechanical design, parts lists and calibration data 2: Halbach jig cannot be assembled and cannot hold standard bars in the Halbach orientation

- **Severity:** critical. **Kind:** bug. **Effort:** M. **Confidence:** high.
- **Files:** `hardware:cad/maser-halbach/generate_halbach_jig.py:35-46`, `hardware:cad/maser-halbach/generate_halbach_jig.py:91-93`, `hardware:cad/maser-halbach/generate_halbach_jig.py:118`, `hardware:cad/maser-halbach/generate_halbach_jig.py:128-135`, `hardware:cad/maser-halbach/generate_halbach_jig.py:161-168`, `hardware:cad/maser-halbach/halbach_16seg_jig.scad:23`, `hardware:cad/maser-halbach/halbach_16seg_jig.scad:33-40`, `hardware:cad/maser-halbach/halbach_24seg_jig.scad:33-40`, `hardware:bom/mechanical/maser_halbach_bom.csv:2`, `hardware:assembly/phase1-maser-assembly.md:14-17`, `twin:src/nv_maser/physics/halbach_3d.py:206-215`

**Evidence.** From an OpenSCAD render plus mesh analysis and magpylib. (a) Orientation: pockets are cut as rotate(phi) translate(r_mid) cube, so every pocket is radially aligned. The magnetisation must point at 2*phi, which is phi relative to the bar's own faces (0, 22.5, 45, 67.5 degrees and so on). The twin models exactly that: polarisation at local angle phi in a block rotated by phi. That needs three custom obliquely magnetised part types, but the BOM buys one through-thickness part and the assembly guide tells the builder to align each bar to the table angle, which the pocket does not allow. With the BOM bar in these pockets at the nearest 90-degree orientation the field is 46.13 mT with 275.8 uT std over +/-3 mm (24 times the 11.36 uT masing limit) and the NV line is 108 MHz off. Rotating each pocket to 2*phi with the standard bar gives 49.988 mT and 3.33 uT, the same as the twin (49.986 mT, 3.36 uT). (b) No way in: the top face has vertices only at r = 19.01 and 26.0; pockets sit behind 1.96 mm end walls and a 4.96 mm mid web. (c) No inner wall: bore radius is r_mid - t/2 = 19.01 mm while the pocket inner face is at 18.99 mm, a wall of -0.02 mm. Each pocket breaks into the bore through a 1.2-1.7 mm slit and the lip is at most 0.04 mm. Force calculation: the bars at phi = 0 and 180 degrees are pulled inward with 0.50 N (50 times their weight), torque reaches 7.8 N*mm, the two rings repel with 2.8 N. (d) The generator checks only the tangential web; shim_liner_radius_mm is never used; the 4 mm side ports leave 0.48 mm webs to the pocket ends. (e) The 24-segment variant with standard 2x3 bars rotated to 2*phi gives 12.8-16.4 uT std before any tolerance, already over the limit.

**Proposed fix.** Generator: cut each pocket as rotate(phi) translate(r_mid) rotate(phi) cube so the bar's magnetisation axis sits at 2*phi; add a pocket-rotation and polarity-key column to the CSV and an engraved arrow per pocket. Make it two open-top trays plus a spacer ring that carries the ports, with bolted caps. Constrain the bore to r_mid - s/sqrt(2) - 1.0 mm wall (17.3 mm for 3.04 mm pockets) and assert radial wall, end wall and port web of at least 0.8 mm. Twin: build the blocks rotated by 2*phi with polarisation along the block axis so the simulated magnet is the part that gets built. Re-tune r_mid and gap for the 24-segment variant or drop it. The smaller bore fits the re-tuned SrTiO3 cavity in a 26 mm can (see the cavity finding).

### Mechanical design, parts lists and calibration data 3: Stated 76% build yield depends on 0.5 degree magnetisation-angle and 0.02 mm position scatter that the build procedure never controls; sorting on strength alone gives 12-35%

- **Severity:** high. **Kind:** inconsistency. **Effort:** L. **Confidence:** high for the sensitivity result; medium for the assumed commercial angle and size tolerances.
- **Files:** `hardware:assembly/phase1-maser-assembly.md:11-13`, `hardware:docs/plans/phase0-1-build-plan.md:21-26`, `hardware:README.md:66-67`, `hardware:cad/maser-halbach/generate_halbach_jig.py:35`, `hardware:cad/imaging-magnet/marble_blocks.csv:2-4`, `twin:src/nv_maser/physics/halbach_3d.py:69-72`, `twin:src/nv_maser/physics/halbach_3d.py:160`, `twin:scripts/real_3d_shimming_study.py:66-70`

**Evidence.** Monte Carlo with the twin's own magnet model, least-squares shimmer and 11.36 uT criterion, 40 seeds per tier: 0.5% / 0.5 deg / 0.02 mm gives 77.5% (reproduces the README); strength scatter alone at 0.5% gives 100%; position alone at 0.05 mm gives 90%; angle alone gives 40% at 1.0 deg and 5% at 1.5 deg; 0.5% / 1.0 deg / 0.05 mm gives 25%; 0.5% / 1.5 deg / 0.05 mm gives 2.5%; 0.5% / 3 deg / 0.07 mm gives 0%. Angle error dominates, yet assembly step 1.2 sorts only flux magnitude, and calls it "axial dipole flux" for bars that are magnetised across 3 mm. The 0.02 mm figure is the pocket clearance, reused as position tolerance; catalogue bars are normally +/-0.1 mm, so oversize bars will not enter a 3.04 mm pocket and undersize ones float by up to 0.07 mm. Separately, B0 is linear in remanence: the ring uses 1.40 T and the imaging magnet 1.45 T for the same N52 grade (grade range 1.43-1.48 T; recoil permeability of about 1.05, which magpylib does not model, takes roughly 2% back). That leaves about +/-2-3% (1-1.5 mT, 30-45 MHz) of uncertainty; 1.45 T gives 51.77 mT and 1419 MHz. All eight shim coils at 1 A (2.6 W) can move the mean field by only 0.445 mT (0.89%). dB0/dr_mid is -5.34 mT/mm, so a 0.1% print-scale error is 3 MHz; magnet temperature moves the NV line by +1.68 MHz/K.

**Proposed fix.** Twin: add a commercial tier (1% / 1-1.5 deg / 0.05-0.1 mm) to the study and quote yield per tier in the README; take remanence from a measured-lot parameter and model recoil permeability (magpylib-material-response). Hardware: measure every bar's moment vector on three axes, then assign bars to slots with a sort-and-place optimiser. Prototype result on 24 simulated lots of 45 bars at 1% / 1 deg / 0.05 mm: yield 12.5% with strength sorting, 45.8% with sort-and-place; median shimmed std 16.6 to 11.5 uT; peak shim current 0.70 to 0.26 A (small sample, yields are +/-10 points). Replace the 0.02 mm clearance with datum-face pockets and a wedge or spring. Give the generator a measured-remanence input that re-solves r_mid and gap (20.84 mm for 1.45 T). If more than 90% yield is needed, add a passive shim-magnet tray or more shim terms.

### Mechanical design, parts lists and calibration data 4: Diamond cut, B0 direction and pump port are mutually inconsistent: neither offered plate has an NV axis along the transverse B0, and the laser port faces the side of the puck

- **Severity:** high. **Kind:** inconsistency. **Effort:** M. **Confidence:** high.
- **Files:** `hardware:docs/SUBSYSTEMS.md:139`, `hardware:docs/research/diamond-and-cavity-sourcing.md:14-15`, `hardware:cad/cavity/generate_cavity_cad.py:70-72`, `hardware:cad/cavity/generate_cavity_cad.py:79-85`, `hardware:cad/maser-halbach/generate_halbach_jig.py:120-125`, `hardware:bom/mechanical/maser_halbach_bom.csv:5`, `twin:config/default.yaml:55`, `twin:config/default.yaml:86`

**Evidence.** The ring's field is across the bore (centre B = 49.98 mT along x), the cavity axis is the bore axis, and SUBSYSTEMS.md puts the plate thickness along the cavity axis, so B0 lies in the plane of the plate. For a {100} plate every in-plane direction is at least 35.3 degrees from all four NV axes; for a {111} plate at least 19.5 degrees. Spin-1 Hamiltonian at 49.986 mT: 0 deg gives 1469.1 MHz; 19.47 deg gives 1706.9 MHz; 35.26 deg gives 2129.3 MHz; 54.74 deg gives 2720.2 MHz. Neither plate named in the sourcing note has a transition within 237 MHz of the cavity. Only a {110} plate with its in-plane <111> clocked to x works, and the clocking matters: 1 deg is +0.7 MHz, 2 deg +2.8 MHz, 3 deg +6.2 MHz. Pump path: the only optical openings are 2.4 mm holes on the midplane along +/-y. They look at the cylindrical side of the puck (13.3 mm of TiO2 or 4.7 mm of SrTiO3 with no radial hole, about 17-21% reflection per surface) and at the 0.5 mm edge of the plate. For the twin's 1.5 mm 1/e2-radius beam a 2.4 mm port passes 72%, so 0.56-1.1 W of a 2-4 W beam lands on copper, and edge-on overlap with the plate is 25% against 91% on the 3x3 face. Absorption length at 10 ppm is 0.18 mm, which fits pumping through the 0.5 mm face, not through 3 mm from the edge. The twin's 3.1 C/W thermal path assumes a copper pedestal that is not drawn.

**Proposed fix.** Specify the diamond as {110}-faced (or define a tilted or edge-on mount) with the <111> direction marked, add a clocking feature good to 1 degree, and put this in the RFQ line before quotes go out. Move the pump to an axial hole in the cavity lid and the shield cap, at least 4.6 mm for a 1.5 mm beam radius or state a smaller beam; an on-axis hole costs TE01-delta no Q because wall currents vanish there. Remove or repurpose the midplane optical ports. Draw the diamond mount (sapphire on the axis, not copper) and recompute the thermal resistance.

### Mechanical design, parts lists and calibration data 5: Probe housing renders as two unconnected bodies with an uncapped maser bay; the stack-up puts the sweet spot 8 mm under the skin and the drawn parts already weigh 1.68 kg

- **Severity:** high. **Kind:** bug. **Effort:** M. **Confidence:** high.
- **Files:** `hardware:cad/probe-housing/generate_probe_housing.py:39-49`, `hardware:cad/probe-housing/probe_housing.scad:2`, `hardware:cad/probe-housing/probe_housing.scad:22-32`, `hardware:README.md:70-76`, `hardware:docs/SUBSYSTEMS.md:16-18`, `twin:src/nv_maser/physics/mri_forward_3d.py:50`

**Evidence.** Mesh analysis of the render finds two shells: a box at z 0-50 mm (68.9 cm3) and a tube at z 53-132 mm (85.2 cm3). The bay cut is centred at h_lower/2 + wall with height h_lower, so it removes z 3-53; that swallows the whole r = 34 mm tube cross-section for 3 mm and leaves the box with no top. The maser bore is cut through the full tube height, so there is no rear wall, and the cable-gland cylinder (r = 8 at z 124-136) subtracts from air. Lower bay is 86 x 74 x 47 mm: the imaging-magnet jig (85.69 x 71.5 x 42.9) fits with 0.15 mm per side in x and leaves 4.1 mm in z for a 4 mm gradient plate plus the RF board. Depth: the twin evaluates the field 15 mm from the magnet face with all coils in the face plane. The gradient plate (4 mm) and housing floor (3 mm) put the skin at 7 mm, so the 45.1 mT, 5,270 ppm point is 8 mm deep in tissue. At 15 mm of tissue the field is 44.1 mT with -0.35 T/m and 47,550 ppm over a 6 mm sphere. Mass from rendered volumes: magnets 980 g, housing 185 g (polycarbonate), imaging-magnet jig 160 g, gradient plate 130 g, Halbach jig 44 g, cavity copper 49 g, shield can 110 g, windings 26 g: 1.68 kg before boards, optics and cables, against a 1.5 kg target. The header comment says 88 x 88 x 135; the real envelope is 92 x 80 x 132.

**Proposed fix.** Rewrite the generator around an explicit stack-up table (floor, RF board, gradient plate, magnet jig, separation, shield, cap) with assertions. Add the shoulder that joins bay and tube, a rear cap with a real gland, a lid split and fastener bosses. Make depth skin-referenced in README and SUBSYSTEMS, then either thin the front stack (RF coil in the 7.6 mm recess over the centre block, gradient windings on a flex of 1.6 mm or less) or re-optimise the magnet for 15 mm below the skin. Generate a mass and centre-of-gravity table from the rendered volumes and fail the check above 1.5 kg.

### Mechanical design, parts lists and calibration data 6: Shield figures are for a sphere and ignore saturation: at the housing's separation the imaging magnet applies 17-54 mT to a 1 mm mu-metal can that saturates near 14 mT

- **Severity:** high. **Kind:** physics-error. **Effort:** L. **Confidence:** high for the sphere/cylinder mix-up and the stray-field values; medium for the exact saturation threshold (thin-shell uniform-field estimate).
- **Files:** `hardware:bom/mechanical/maser_halbach_bom.csv:9`, `hardware:docs/SUBSYSTEMS.md:68`, `hardware:docs/SUBSYSTEMS.md:105`, `hardware:docs/plans/phase0-1-build-plan.md:36-40`, `hardware:assembly/phase1-maser-assembly.md:32-33`, `twin:src/nv_maser/physics/shielding.py:101`, `twin:src/nv_maser/physics/shielding.py:309-352`, `twin:scripts/real_3d_shimming_study.py:142`

**Evidence.** The study script calls MuMetalShellConfig(inner_radius_mm=27, thickness_mm=1) and inherits shell_shape="sphere": attenuation 1149 (61.2 dB) and 82.7 g, exactly the numbers in the hardware BOM and docs. The same module gives 58.9 dB and 110-124 g for the cylinder the BOM actually describes. shielding.py has no saturation term. Field of the twin's imaging magnet on the axis behind it: 55.9 mT at 71 mm from the patient face, 39.3 mT at 80 mm, 27.7 mT at 90 mm, 18.9 mT at 102 mm; the committed housing puts the maser centre 72-106 mm back. Unshielded, the field varies by 1.45 mT std across the 3 mm diamond (29,000 ppm against a 227 ppm limit). A thin high-permeability shell concentrates flux to about 1.5*B*r/t (sphere) or 2*B*r/t (cylinder, transverse field): 30 mT becomes 1.2-1.7 T in a 1 mm wall against a saturation of about 0.75 T, so the shell stops shielding above roughly 14-18 mT. The can's pull on the imaging magnet and its effect on the sweet spot are not modelled anywhere.

**Proposed fix.** Twin: make the cylinder the default for the can, add a saturation check that warns or raises when the wall flux density exceeds saturation, and take the incident field from the magnet model instead of a fixed 30 mT. Hardware: correct the BOM and doc numbers; design a two-layer shield (outer 2-3 mm low-carbon steel or cobalt-iron to carry the flux, inner mu-metal) or increase the separation; clock the ring so its B0 is perpendicular to the stray field, which makes the sensitivity second order. Confirm with a nonlinear magnetostatic finite-element run that includes the effect on the sweet spot.

### Mechanical design, parts lists and calibration data 7: Imaging-magnet jig: the centre-block pocket is a sealed internal void, and nothing is designed to hold block forces of 267-399 N

- **Severity:** high. **Kind:** bug. **Effort:** M. **Confidence:** high.
- **Files:** `hardware:cad/imaging-magnet/generate_marble_jig.py:33-35`, `hardware:cad/imaging-magnet/generate_marble_jig.py:53-55`, `hardware:cad/imaging-magnet/marble_3block_jig.scad:17-19`, `hardware:cad/imaging-magnet/marble_blocks.csv:2-4`, `hardware:cad/imaging-magnet/README.md:9-12`

**Evidence.** Mesh analysis: an enclosed void at x +/-11.91, y +/-31.8, z -39.4 to -7.1 mm (48.9 cm3) under 7.1 mm of solid material and closed in y by 3.95 mm walls, so the centre block cannot be inserted. Force calculation on the three blocks: the centre block is pushed toward the patient side with 267 N; each outer block is pulled inward with 399 N and downward with 134 N (block weights are 3-3.5 N; forces sum to zero as they should). The outer pockets are open-topped with no lid. There is no BOM for 947 g of custom blocks (18.71 x 63.5 x 33.32 and 23.72 x 63.5 x 31.30 mm, magnetised through the short x dimension) and no assembly procedure for this magnet. The CSV says "+X (1.45 T)" and the docs say B0 is along +X; with +X blocks the field at the sweet spot is 45.1 mT along -X.

**Proposed fix.** Generator: open the centre pocket through the floor with a bolted base plate, or from the top with a structural recess cap; add a bolted non-magnetic lid; size webs, caps and fasteners for at least twice the computed loads and emit a forces table next to the CSV. Add an imaging-magnet BOM (stacks of catalogue blocks or a custom quote) and an insertion procedure that uses a screw press. Correct the field sign in the docs.

### Mechanical design, parts lists and calibration data 8: The 4x4 Hall array is specified where the diamond and cavity are, at a pitch smaller than the sensor package, and its assumed accuracy is not reachable with Hall parts

- **Severity:** high. **Kind:** inconsistency. **Effort:** M. **Confidence:** medium-high (geometry and the 227 ppm requirement are certain; sensor range and matching figures are from memory of the datasheet class).
- **Files:** `hardware:bom/electronics/shimming_controller_bom.csv:8`, `hardware:pcb/shimming-controller/DESIGN.md:8-9`, `hardware:pcb/shimming-controller/DESIGN.md:26`, `hardware:docs/plans/phase0-1-build-plan.md:28-34`, `hardware:docs/SUBSYSTEMS.md:97`, `hardware:assembly/phase1-maser-assembly.md:36-37`, `twin:config/default.yaml:68-70`

**Evidence.** DESIGN.md places 16 sensors across a +/-2.4 mm active zone, a pitch of 1.6 mm. The BOM part MLX90393ELW is a 3 x 3 mm package, so a 4x4 grid needs at least 12 mm. That volume is also the 4.4 mm bore of the dielectric, inside a closed copper can, where the diamond sits. The masing limit of 11.36 uT on 50 mT is 227 ppm: sensor-to-sensor sensitivity would have to be matched and stable to well under 227 ppm, while Hall ICs are percent-class with hundreds of ppm per kelvin, and 50 mT is at or near the top of this part's range (to be confirmed against the datasheet). The twin models only 100 nT of additive noise, no gain or offset error, with sensors inside the active zone, and the 97% closed-loop figure in the build plan rests on that.

**Proposed fix.** Twin: place sensors where they can physically exist (a ring at about 17-18 mm radius outside the can, or none), add per-sensor gain, offset and temperature errors, and test whether interior field terms are still recoverable; continuing inward from a ring relaxes the matching requirement to about 0.1% for gradient terms. Hardware: set static shim currents at build time from a map taken with one scanned sensor, which is what FORMAT.md already describes, and trim at run time on the NV signal itself (ODMR or maser frequency and linewidth). Update the BOM, DESIGN.md and assembly guide, and add a bore-insert scanner carrier to cad/.

### Mechanical design, parts lists and calibration data 9: Gradient plate: winding grooves are sealed voids, the Gy and pre-polarisation features are not drawn, and a 0.35 T pre-polarisation coil is not possible in this plate

- **Severity:** medium. **Kind:** bug. **Effort:** M. **Confidence:** high.
- **Files:** `hardware:cad/gradient-coils/generate_gradient_coils.py:5-8`, `hardware:cad/gradient-coils/generate_gradient_coils.py:34-42`, `hardware:cad/gradient-coils/planar_gradients.scad:14-22`, `hardware:cad/gradient-coils/README.md:6-10`, `hardware:docs/SUBSYSTEMS.md:120-124`, `hardware:assembly/phase1-maser-assembly.md:53-58`, `twin:src/nv_maser/physics/mri_forward_3d.py:62-68`, `twin:src/nv_maser/physics/mri_forward_3d.py:279-300`

**Evidence.** Mesh analysis: two enclosed annular voids at z -0.8 to +0.8 mm inside the 4 mm plate, because the groove cylinders use center = true; no wire can be laid in them. The docstring promises Gy butterfly channels and a pre-polarisation bay; the drawing has neither. In the twin the four Gy loops have conductors along x = 0 and y = +/-2 mm, straight through the 34 mm RF aperture (12 conductors on the centre line), where the plate has a hole and the RF coil sits. The Gx numbers are right: 1.335 mT/m/A at 15 mm from the coil plane (1.53 at 13 mm); the axial field is nulled at the coil plane, not at depth (38 uT/A at 15 mm, harmless). Pre-polarisation: a flat coil of 25-35 mm mean radius gives 14-16 uT per ampere-turn at 15 mm, so 0.35 T needs 22-25 thousand ampere-turns. Using the whole 4 x 36 mm annulus at 60% copper, that is 270 A/mm2, about 24 kW, and about 360 K/s of adiabatic heating.

**Proposed fix.** Cut the grooves from one face, or move to a two-layer board or flex and generate the copper from the same coordinates the twin uses. Add Gy channels routed around the RF aperture and recompute the 10.13 mT/m/A figure in the twin with that routing. Remove the 0.35 T claim from the generator, assembly guide and SUBSYSTEMS, or replace it with what the copper allows (500 ampere-turns is about 7.5 mT). Size the plate to the housing bay.

### Mechanical design, parts lists and calibration data 10: BOM lines contradict the drawings and the electrical ranges, and the largest assemblies have no BOM

- **Severity:** medium. **Kind:** inconsistency. **Effort:** S. **Confidence:** high for the arithmetic and drawing mismatches; medium for the vendor part-number scheme.
- **Files:** `hardware:bom/mechanical/maser_halbach_bom.csv:2`, `hardware:bom/mechanical/maser_halbach_bom.csv:7`, `hardware:bom/mechanical/maser_halbach_bom.csv:8`, `hardware:bom/mechanical/maser_halbach_bom.csv:9`, `hardware:bom/electronics/shimming_controller_bom.csv:5`, `hardware:bom/electronics/shimming_controller_bom.csv:6`, `hardware:bom/electronics/shimming_controller_bom.csv:7`, `hardware:bom/electronics/shimming_controller_bom.csv:12`

**Evidence.** All five CSVs parse cleanly and the header matches AGENTS.md; the extended total is $5,701.15 and is recorded nowhere. Mechanical BOM line 7 buys a "Sapphire or SrTiO3" ring with part number AL2O3-DR-1470, while the drawings are TiO2 or SrTiO3; a sapphire-filled R16.5 x H24 cavity cannot go below about 4.0 GHz (12.72 GHz divided by sqrt(10)). Line 8 is a board edge-launch SMA used as the cavity coupling port; an SMA body cannot pass the 5.04 mm gap between the rings or the 4 mm jig port, and there is 1 mm between the 52 mm jig and the 54 mm can. Line 9 carries the sphere numbers (see the shield finding). Line 2's part number N52-3X3X15MM follows neither named vendor's scheme, and 45 bars for 32 slots allows 71% acceptance. Shim BOM line 6: INA240A2 is the 50 V/V option, so 1 A x 0.1 ohm x 50 is 5 V of swing each way; on a 5 V rail with a mid reference it clips near +/-0.5 A (near +/-0.33 A into a 3.3 V ADC); the A1 option (20 V/V) gives +/-2 V. Line 7: WSL2512R1000FEA is the 1% tolerance code, described as 0.1%. Lines 5 and 12 still say 5 ohm / 100 uH (already known); the unstated consequence is that with 0.32 ohm coils on +/-12 V rails each OPA548 dissipates about 11.6 W at 1 A and about 3 W at 0.25 A. No BOM exists for the imaging magnet, gradient coils and drivers, housing, shield hardware, non-magnetic fasteners, the puck as drawn, or the diamond mount.

**Proposed fix.** Correct the lines: dielectric material and dimensions from the solver output, a semi-rigid coax feed with a formed loop instead of the edge-launch connector, INA240A1, a 0.1% shunt part or a corrected description, lower driver rails or a stated dissipation. Add the missing BOM files and a generated bom/SUMMARY.md with per-subsystem and grand totals. Lint all of this in CI.

### Mechanical design, parts lists and calibration data 11: No tests, CI, requirements or single source of numbers; generators hard-code text and write platform-dependent line endings

- **Severity:** medium. **Kind:** infra. **Effort:** M. **Confidence:** high.
- **Files:** `hardware:cad/cavity/generate_cavity_cad.py:53-55`, `hardware:cad/maser-halbach/generate_halbach_jig.py:53`, `hardware:cad/maser-halbach/generate_halbach_jig.py:96-99`, `hardware:cad/imaging-magnet/generate_marble_jig.py:26`, `hardware:cad/maser-halbach/README.md:14-15`, `hardware:AGENTS.md:13`, `hardware:AGENTS.md:36`, `hardware:AGENTS.md:107`, `twin:config/default.yaml:13-17`, `twin:config/default.yaml:43-47`

**Evidence.** Generators can only write next to themselves, so I ran copies outside the repo: all 12 outputs match the working tree byte for byte on Windows. The index stores LF (core.autocrlf=true, no .gitattributes). csv.writer emits CRLF on every OS, so on Linux the three CSVs regenerate with carriage returns (33 and 4 in the two I compared) and differ from the committed blobs, while the .scad files match; a regenerate-and-diff check would fail there. Geometry constants are retyped from the twin with nothing to detect drift. Header comments are literals: "f0 = 1.4700 GHz" on every cavity, "32.0 mm housing OD" on the 35 mm can, "49.96 mT" against 49.99 mT elsewhere, and the Halbach README says 54 mm jig OD where the drawing is 52 mm. AGENTS.md still names FreeCAD/Fusion, cad/halbach/, a 500 mA shim limit and an undecided MCU, and calls the twin's default.yaml canonical although that file describes an 8-segment 7/15 mm ring with 6 mm, 5 ohm coils.

**Proposed fix.** A minimal useful suite, as pytest plus one workflow: (1) regenerate into a temp directory and diff, after adding an --out-dir option, newline="/n" and lineterminator="/n" in the generators, and a .gitattributes with text=auto eol=lf and *.npz binary; (2) parse the segment tables: 2N rows, theta = 2*phi mod 360, radius, z, pocket rotation, minimum walls and webs; (3) headless OpenSCAD render of every .scad, then assert one body, no enclosed voids, bounding box equal to the declared envelope, and volume into a mass budget; (4) stack-up assertions: cavity radius plus coil build inside bore minus wall, jig inside can inside housing bore, lower-bay height, skin-referenced depth; (5) BOM lint: header, seven fields, numeric columns, totals file, sense range I*R*G within the swing, wire length within the spool, magnets at least 2N; (6) npz lint against FORMAT.md plus manifest hashes and the README table values; (7) an optional job with the twin pinned by commit: generator constants equal the twin's dataclass defaults, the 3D reference map regenerates bit-identically, B0 from the CSV within 0.1% of 50 mT, an independent cavity solve within 0.5% of 1.470 GHz, stray field at the maser below the shield limit; (8) requirements-dev.txt (numpy, scipy, magpylib, pytest, skidl) and OpenSCAD in the workflow; (9) one specs file that feeds the generators and the doc tables, with a search for stale numbers. Update AGENTS.md and add a hardware config file to the twin that describes the device actually drawn.

### Mechanical design, parts lists and calibration data 12: Calibration files are clean and reproducible, but the reference set and the acceptance rule would mislead a first measurement

- **Severity:** low. **Kind:** docs. **Effort:** S. **Confidence:** high.
- **Files:** `hardware:calibration/README.md:12-13`, `hardware:calibration/README.md:24`, `hardware:calibration/FORMAT.md:27`, `hardware:calibration/FORMAT.md:124-131`, `hardware:calibration/halbach_16seg_precision_ref.npz`, `hardware:calibration/halbach_24seg_precision_ref.npz`, `twin:src/nv_maser/calibration/field_map.py:119-142`, `twin:src/nv_maser/calibration/field_map.py:206-247`, `twin:src/nv_maser/physics/halbach_3d.py:237-258`

**Evidence.** Structure is fine (see summary). Problems: (a) the README's comparison example loads the 2D-multipole halbach_16seg_precision_ref.npz, not the 3D file the same README calls the primary build target. (b) The two 2D references describe the abandoned 7/15 mm ring and are normalised to exactly 50.000 mT. (c) "RMS residual vs simulation < 500 ppm" is computed by compare_maps with the mean included, but the mean field of a good build moves by about 890 ppm (one sigma, 0.5% strength scatter over 32 bars), by -1200 ppm per kelvin, and by 2-3% with the lot's remanence, so a good magnet fails the rule. (d) The 3D reference stores the field magnitude under a key that FORMAT.md describes as the axial Z component (naming already known; the magnitude-versus-component point is new). (e) b0_nominal is the mean over a +/-3 mm square (grid mask) while uniformity uses a 3 mm-radius circle: 2212 against 1646 ppm peak-to-peak for the same map. (f) No fields for temperature, plane height, component, probe, uncertainty or schema version; no checksums or provenance; and no format for per-coil response maps, which the firmware's missing control matrix needs. The manual-write example in FORMAT.md does round-trip through the twin loader.

**Proposed fix.** Define FORMAT v2 with optional keys (schema_version, component, z_mm, temperature_c, probe, sigma_b, twin_commit). Make acceptance a mean-removed residual plus a separate B0 window. Point the README example at the 3D reference and move the 2D files to calibration/legacy/. Specify a coil-response file (8 x H x W in T/A). Add a MANIFEST.json with sha256 and the generating command. Pick one active-zone mask convention in the twin.

### Capabilities the reviewer proposed

- Cavity verification and design-closure solver. An axisymmetric full-wave TE0n eigen-solver as the reference for cavity dimensions, replacing the separable formula for final numbers. The prototype (about 60 lines, 3 s per solve, single thread) is validated to 3 ppm on the analytic TE011 case and within 2% of the textbook dielectric-resonator fit. Extend it with the bore, diamond mount, support, tuning plunger, anisotropic rutile and temperature-dependent SrTiO3 permittivity; run a tolerance Monte Carlo (radius, permittivity, height) to specify the tuner range and thermal stability; write puck and shield dimensions into a shared specs file that generate_cavity_cad.py consumes. Follow with a 3D run (openEMS or Palace, on the GCP credits) for the non-axisymmetric parts: ports, coupling loop and external Q, slots.
- Measured-magnet sort-and-place and passive-shim optimiser, with a yield simulator that uses realistic tolerances. Input is a CSV of each bar's measured 3-axis moment; output is the slot and flip assignment (annotated segment table and jig engraving), the predicted field map in the calibration format, shim currents and pass probability. The prototype, on 24 simulated lots of 45 bars at 1% / 1 degree / 0.05 mm, raised yield from 12.5% to 45.8%, cut median shimmed non-uniformity from 16.6 to 11.5 uT and peak shim current from 0.70 to 0.26 A. Next steps: include recoil permeability and the measured lot remanence, re-solve r_mid and gap from them, and design a passive shim-magnet tray from a measured map so yield can exceed 90%.
- Single-source parametric assembly with automated buildability checks. One specs file drives every generator and an assembly.scad that places all parts. A headless OpenSCAD render feeds mesh checks (one connected body per part, no enclosed voids, minimum wall, zero pairwise interference, an insertion path for every magnet), a mass and centre-of-gravity budget against 1.5 kg, and radial and axial stack-up assertions. A whole-probe magnet model adds the imaging magnet's stray field at the maser, forces on every magnet as jig load cases, and a nonlinear finite-element check of shield saturation and its effect on the sweet spot (GetDP or Elmer on a GCP VM, since magpylib is linear). Most pieces were prototyped in this audit: void and body detection, mass budget, stray field, forces.

## Electronics and firmware (hardware)

Scope: nv-maser-hardware-advance pcb/ (three SKiDL generators, DESIGN.md, .kicad_pro), firmware/shimming-controller, the electronics BOMs, and the twin code they claim to match (closed_loop.py, feedback.py, lstsq_baseline.py, onnx_export.py, up_conversion.py, surface_coil.py, scripts/real_3d_shimming_study.py). Read-only: both repos are still clean in git status.

Verdict: the electronics and firmware layer is an unexecuted draft that cannot work as committed.
- Firmware: does not build (non-existent library dependency); builds for the wrong board; would read a 50 mT field through a +-4.9 mT scale from unconfigured sensors; collides sensors 8-15 with sensor 7 on the I2C bus; takes about 22 ms per loop instead of 1 ms; never enables the DAC reference; has no fault handling.
- Control concept: the absolute Hall law needs about 0.03 % sensor-to-sensor gain matching, which the chosen part cannot give. A baseline-referenced law fixes this in simulation.
- Boards: the three SKiDL scripts crash before emitting a netlist and describe block diagrams only (the README already says the KiCad projects are placeholders). The current-sense amplifier, RF tune/match capacitors and read-out frequency plan have arithmetic errors.
- Good news from the same checks: the shim-study ridge in the twin is mis-scaled. With a correctly scaled solve the same coils reach about 2.7 uT (54 ppm) and about 100 % yield instead of the published 168 ppm and 76 %, and the firmware's integrating law beats the twin's absolute mode in the twin's own stress test (3.8 uT against 9.7 uT).
- Concept-level: with the +28 dB varactor front end, the twin's own Friis functions show the maser contributes 0.2 K of a 319 K system. The whole 1.47 GHz chain buys about 3 % SNR over an ordinary 2 MHz preamp on a room-temperature coil.

What was run:
- PlatformIO 6.1.19 / ststm32 20.1.0 builds of scratch copies: as committed it fails; with the lib_deps line removed it compiles (43.5 kB flash).
- A registry query for the missing library.
- Single-thread twin simulations that reproduce the published 89 % / 9.70 uT and 76 / 20 / 4 % figures before varying them.
- Datasheet checks against Melexis MLX90393 Rev 012 and TI DAC8568 (SBAS430F), TCA9548A, INA240 and OPA548.

Not run:
- SKiDL is not installed and nothing was installed; the crash is verified against the upstream Part constructor source only.
- MLX90393 noise values could not be read from the datasheet plots. The simulations show white noise up to 5 uT does not matter; gain mismatch does.

Findings 9, 10, 15, 16 and 17 reach into twin physics, cavity and diamond areas; they are included because they change the electronics requirements.

Scratch artefacts (outside both repos):
- scratch:py/rf_checks.py
- scratch:py/loop_check.py
- scratch:py/loop_setup.py
- scratch:py/loop_check2.py
- scratch:py/loop_check3.py
- scratch:py/ridge_check.py
- scratch:py/nv_orient.py
- scratch:py/misc_check.py
- scratch:fw_asis (failing build copy)
- scratch:fw_nolib (compiling build copy)

| # | Severity | Kind | Finding |
|---|---|---|---|
| 1 | critical | bug | MLX90393 readout is hard-coded to a +-4.9 mT scale on an unconfigured sensor, so the 50 mT field can never be measured |
| 2 | critical | physics-error | Absolute-reference law I += 0.5*K*(B_meas - B0) needs about 0.03 % sensor-to-sensor gain matching; with real Hall sensors it makes the field worse than no shimming |
| 3 | critical | bug | DAC8568 internal reference is never enabled, the BOM grade powers up at zero scale, and there is no output-enable interlock |
| 4 | high | bug | Mux scan leaves MUX0 channel 7 connected while reading MUX1, so sensors 8-15 share the bus with sensor 7 |
| 5 | high | bug | The loop cannot run at 1 kHz: about 22-25 ms per scan, with the I2C clock above both devices' limit |
| 6 | high | bug | No failsafe: one bad sensor sample rails all coils, and the INA240 fault check named in the header does not exist |
| 7 | high | infra | Firmware does not build as committed and is configured for a different board than the BOM |
| 8 | high | missing-feature | There is no path from the twin to the firmware's K matrix, and the ONNX option cannot meet the 1 ms budget |
| 9 | high | physics-error | Ridge in the 3D shim study is mis-scaled: the published 76 % / 20 % / 4 % yields and the 89 % closed-loop figure are regularisation artefacts |
| 10 | high | inconsistency | Twin closed-loop model has zero transport delay, three unused timing parameters, and a sensor grid that cannot be built |
| 11 | high | bug | INA240A2 with a 0.1 Ohm shunt saturates at about +-0.3 to +-0.5 A and cannot sense the +-1 A range |
| 12 | high | bug | RF coil tune/match values do not match the coil at either Larmor frequency, and the BOM capacitors do not exist in that series |
| 13 | high | bug | Signal-chain frequency plan: the shared LO returns the signal to 2 MHz, not to baseband, and the LO drive is 8 dB short |
| 14 | high | physics-error | Noise budget: behind the +28 dB varactor stage the maser contributes 0.2 K of a 319 K system, and the chain gains about 3 % over an ordinary 2 MHz preamp |
| 15 | high | physics-error | Cavity-to-NV tuning tolerances are 15 to 150 times too loose, and neither firmware nor twin regulates or scores the mean field |
| 16 | high | physics-error | As documented, no NV axis lies along B0: a {100} or {111} plate with its thickness along the cavity axis resonates at 2.13 or 1.71 GHz, not 1.47 GHz |
| 17 | high | bug | All three SKiDL generators fail before emitting a netlist, and what they describe is a block diagram |
| 18 | medium | inconsistency | Driver stage power: +-12 V OPA548s burn tens of watts to deliver about one watt into 0.42 Ohm, and the current limit is stated two ways |
| 19 | low | inconsistency | RF_50ohm net class width of 0.9 mm is about 29 Ohm on the standard 4-layer stackup named in the BOM |

### Electronics and firmware 1: MLX90393 readout is hard-coded to a +-4.9 mT scale on an unconfigured sensor, so the 50 mT field can never be measured

- **Severity:** critical. **Kind:** bug. **Effort:** M. **Confidence:** high.
- **Files:** `hardware:firmware/shimming-controller/src/main.cpp:73-98`, `hardware:firmware/shimming-controller/src/main.cpp:148`, `hardware:bom/electronics/shimming_controller_bom.csv:8`

**Evidence.** main.cpp:97 multiplies a signed 16-bit count by 0.15e-6 T, so |B| can never exceed 32768 x 0.15 uT = 4.915 mT. Line 148 then subtracts 0.050 T, so every sensor error is at most -45.08 mT whatever the real field is. Melexis datasheet Rev 012: Table 17 gives 0.150 uT/LSB for GAIN_SEL=7, RES=0; Table 21 gives a +-2^15 two's-complement output at RES=0, so that setting clips at +-4.9 mT. main.cpp contains no register write (command 0x60) at all; it runs on the NVM defaults (GAIN_SEL=7, RES=0, DIG_FILT=0, OSR=0), and the datasheet's parameter table notes that the default filter settings are not a permitted combination with the default HALLCONF=0xC. Table 9 specifies magnetic saturation onset at 50 mT minimum for the -011 option in the BOM, so in-plane (X) sensing at B0 = 50 mT has no linear margin even at the lowest gain. The status byte is discarded (line 88) and SM is sent without the status read the command frame includes, so a failed or unfinished conversion looks like data.

**Proposed fix.** Add a per-sensor init: EX, RT, write registers 0x00 and 0x02, read them back and refuse to run on mismatch. Mount the sensors with chip Z along B0 and read Z only: GAIN_SEL=1, RES_Z=1 gives 1.936 uT/LSB and +-63 mT (Table 17), with a permitted DIG_FILT/OSR pair (e.g. OSR=0, DIG_FILT=2), SM/RM 0x38/0x48. Check the status ERROR bit and byte count on every read, and read the status after SM. Derive the scale constant in shim_config.h from the chosen gain and resolution. Add a host unit test against a register-level MLX90393 model. Confirm Z-axis linearity at 50 mT on the bench or with Melexis.

### Electronics and firmware 2: Absolute-reference law I += 0.5*K*(B_meas - B0) needs about 0.03 % sensor-to-sensor gain matching; with real Hall sensors it makes the field worse than no shimming

- **Severity:** critical. **Kind:** physics-error. **Effort:** M. **Confidence:** high.
- **Files:** `hardware:firmware/shimming-controller/src/main.cpp:144-151`, `twin:src/nv_maser/physics/feedback.py:117-133`, `twin:src/nv_maser/config.py:705-713`

**Evidence.** I emulated main.cpp's law (K = LSQ map x RBF reconstruction from the twin, alpha = 0.5) inside the twin's own 3D stress scenario (scripts/real_3d_shimming_study.py section 2, 2 s, limit 11.36 uT). Ideal sensors: 98.6 % masing, 3.78 uT. Per-sensor gain mismatch sigma 0.01 %: 98.6 %, 4.50 uT, currents to 0.91 A. Sigma 0.1 %: 0.2 % masing, 15.3 uT, coils railed at +-1 A. Sigma 1 %: 70.6 uT (unshimmed is 19.1 uT). Offsets sigma 100 uT: 0 %, 32 uT. White noise is not the issue: 0.1, 1 and 5 uT rms give identical results. MLX90393 datasheet Table 9: sensitivity thermal drift +-3 %, offset thermal drift up to +-1000 LSB (+-150 uT at GAIN_SEL=7). The twin's HallSensorArray models only 100 nT additive noise, i.e. about 2 ppm absolute accuracy at 50 mT, so this never shows up in its results.

**Proposed fix.** Use a baseline-referenced law: e[s] = B[s] - B_ref[s], with B_ref captured per sensor after a commissioning shim. Same emulation with 1 % gain mismatch plus 100 uT offsets: 98.8 % masing / 3.83 uT at ideal timing, 94.1 % / 5.37 uT with the 22 ms scan. Take the static shim from a scanned single-probe map or from ODMR linewidth, not from the array. Add per-sensor gain, offset and temperature-coefficient terms to HallSensorArray and a regression test that the controller survives 1 % mismatch.

### Electronics and firmware 3: DAC8568 internal reference is never enabled, the BOM grade powers up at zero scale, and there is no output-enable interlock

- **Severity:** critical. **Kind:** bug. **Effort:** M. **Confidence:** high.
- **Files:** `hardware:firmware/shimming-controller/src/main.cpp:115-118`, `hardware:firmware/shimming-controller/src/main.cpp:35-50`, `hardware:bom/electronics/shimming_controller_bom.csv:3`, `hardware:pcb/shimming-controller/generate_schematic.py:32-56`

**Evidence.** TI SBAS430F sections 8.2.4, 8.2.8 and 8.3.1: the 2.5 V internal reference is off after power-up and is switched on only by the 32-bit command 0x08000001. The setup() comment says it initialises the internal reference, but the code only writes eight channel codes, and the BOM has no external reference, so VOUT stays near 0 V for every code. The same datasheet states grades A and C reset to zero scale and B and D to midscale; the BOM lists DAC8568ICPW (grade C, gain 2). With the firmware mapping (32768 = 0 A) zero scale is -full-scale, i.e. -1 A on all eight coils from power-up. The frame format (control 0011, address, data << 4) and SPI mode 1 are correct. OPA548 E/S (disable) and ILIM pins and the DAC's CLR/LDAC/VREF pins are absent from the generator and never driven.

**Proposed fix.** Send 0x08000001 before the first channel write and wait for the reference to settle. Change the BOM to DAC8568IDPW (midscale reset). Hold every OPA548 E/S low by default (its thresholds are referenced to V-, so level-shift from the MCU) and release only after midscale is written and sensors pass self-test. Fit RCL = 57.5 kOhm for a 1 A hardware limit (ILIM = 15000 x 4.75 / (13750 + RCL)). Program the clear code to midscale and wire CLR to the fault/watchdog line.

### Electronics and firmware 4: Mux scan leaves MUX0 channel 7 connected while reading MUX1, so sensors 8-15 share the bus with sensor 7

- **Severity:** high. **Kind:** bug. **Effort:** S. **Confidence:** high.
- **Files:** `hardware:firmware/shimming-controller/src/main.cpp:52-56`, `hardware:firmware/shimming-controller/src/main.cpp:68-79`, `hardware:firmware/shimming-controller/src/main.cpp:100-101`

**Evidence.** select_mux_channel() writes only the addressed TCA9548A, and disable_mux() is called for both muxes only after the 16-sensor loop. After s = 7, MUX0 still holds 0x80. For s = 8..15 MUX1 enables another channel, so two MLX90393 at the same address 0x0C are on the upstream bus: both accept the SM command and both drive SDA during RM, giving the wired-AND of two different data words. In addition, select_mux_channel ignores the endTransmission() result (a failed select reads the previous sensor into the wrong slot), and a NACK on SM silently keeps the stale value (line 78).

**Proposed fix.** Write 0x00 to the other mux before every select (or at least when crossing from s = 7 to s = 8). Check every endTransmission() return and count faults per sensor. A behavioural TCA9548A model in a host test catches this class of bug.

### Electronics and firmware 5: The loop cannot run at 1 kHz: about 22-25 ms per scan, with the I2C clock above both devices' limit

- **Severity:** high. **Kind:** bug. **Effort:** M. **Confidence:** high.
- **Files:** `hardware:firmware/shimming-controller/src/main.cpp:68-99`, `hardware:firmware/shimming-controller/src/main.cpp:113`, `hardware:firmware/shimming-controller/include/shim_config.h:11`, `hardware:pcb/shimming-controller/DESIGN.md:28-29`, `hardware:bom/electronics/shimming_controller_bom.csv:9`

**Evidence.** Each of the 16 sensors gets its own SM, a blocking delayMicroseconds(1200) and an RM: 19.2 ms of delay plus about 130 bit-times of bus traffic per sensor (2.1 ms total at 1 MHz, 5.2 ms at 400 kHz), i.e. 21-25 ms per scan (40-47 Hz). CONTROL_PERIOD_US = 1000 is therefore always expired, and the line-113 comment claiming 16 sensors in under 500 us is impossible (bus traffic alone is 2.1 ms). Wire.setClock(1000000) exceeds the 400 kHz maximum of both the TCA9548A and the MLX90393 (datasheet I2C tables). 1200 us is also below the datasheet single-measurement total for three axes (220 + 360 + 3 x 259 + 100 = 1457 us nominal). Emulating the 22 ms sequential scan in the twin stress scenario with the same law: masing time falls from 98.7 % to 90.0 % over 2 s (mean 3.78 to 6.10 uT) and from 99.5 % to 60 % over the first 200 ms, because a cold start needs about five scans.

**Proposed fix.** Start all conversions together (TRIG pin, or a broadcast SM), convert one axis only with a permitted filter setting, then read back at 400 kHz. In the same emulation a 7 ms simultaneous cycle gives 93.8 % and a 2 ms cycle 96.5 %. For a true 1 kHz loop move the sensors to SPI with DRDY. Run the loop from a timer and set CONTROL_PERIOD_US to the measured achievable value. Correct the rate in DESIGN.md, the BOM note and the twin's FeedbackConfig.

### Electronics and firmware 6: No failsafe: one bad sensor sample rails all coils, and the INA240 fault check named in the header does not exist

- **Severity:** high. **Kind:** bug. **Effort:** M. **Confidence:** high.
- **Files:** `hardware:firmware/shimming-controller/src/main.cpp:9`, `hardware:firmware/shimming-controller/src/main.cpp:28`, `hardware:firmware/shimming-controller/src/main.cpp:74-79`, `hardware:firmware/shimming-controller/src/main.cpp:129-152`

**Evidence.** With the K matrix the twin would export for this geometry, max |K| = 1253 A/T. A sensor that NACKs from boot keeps its initial 0.0 T (line 28, line 78), so its error is -50 mT and the update is 0.5 x 1253 x 0.05 = 31 A demanded: +-1 A clamp in one iteration, held as long as the fault lasts. A 1 mT glitch on one sensor is a 0.63 A step. The header (line 9) says the loop checks INA240 fault limits, but there is no ADC read anywhere. There is no watchdog, no I2C timeout handling, no ramp-down state. The zero-K guard returns before any sensor is read, so no telemetry is ever available.

**Proposed fix.** Gate every sample (status ERROR bit, |B - B_ref| window, stale counter). On N consecutive faults hold, then ramp currents to zero and assert the OPA548 disable line. Add a per-step slew limit and the independent watchdog. Read ISENSE through the ADC and trip when it disagrees with the command. Add host tests for each fault path.

### Electronics and firmware 7: Firmware does not build as committed and is configured for a different board than the BOM

- **Severity:** high. **Kind:** infra. **Effort:** S. **Confidence:** high.
- **Files:** `hardware:firmware/shimming-controller/platformio.ini:2-14`, `hardware:firmware/shimming-controller/src/main.cpp:21`, `hardware:README.md`

**Evidence.** Running pio run on an unmodified copy (PlatformIO 6.1.19, ststm32 20.1.0) stops with: UnknownPackageError: Could not find the package with 'sparkfun/SparkFun MLX90393 Magnetometer @ ^1.0.3' requirements. pio pkg show confirms the package is not in the registry (six MLX90393 libraries exist, none from SparkFun), and main.cpp never includes it. With that one line removed the code compiles cleanly (43,524 bytes flash, 2,092 bytes RAM). board = nucleo_h743zi builds for the STM32H743ZIT6 Nucleo, whose clock setup expects an 8 MHz bypass clock from the on-board ST-LINK and calls Error_Handler if it is missing; the BOM is a bare STM32H743VIT6 on a custom PCB with no clock source listed. Pin assignments exist only implicitly through the Nucleo variant (D10 = PD14 for SYNC, SPI on PA5/PB5, I2C on PB8/PB9) and appear in neither DESIGN.md nor the generator.

**Proposed fix.** Delete the lib_deps line. Add a custom board definition for the real MCU and crystal (weact_mini_h743vitx and devebox_h743vitx are VIT6 definitions already in the platform and make a starting point). Put the pin map in one header generated from the schematic source and reference it from DESIGN.md. Add CI jobs for pio run and a native unit-test environment.

### Electronics and firmware 8: There is no path from the twin to the firmware's K matrix, and the ONNX option cannot meet the 1 ms budget

- **Severity:** high. **Kind:** missing-feature. **Effort:** M. **Confidence:** high.
- **Files:** `hardware:firmware/shimming-controller/include/shim_config.h:17-23`, `hardware:firmware/shimming-controller/src/main.cpp:26`, `hardware:bom/electronics/shimming_controller_bom.csv:2`, `hardware:pcb/shimming-controller/DESIGN.md:29`, `hardware:AGENTS.md:87`, `twin:src/nv_maser/export/onnx_export.py:25-90`

**Evidence.** g_kmat is zero-initialised with no loader, serial protocol or generated header, and the twin has no exporter for an 8x16 A/T matrix (no match for the struct or header name anywhere in src or scripts), so the firmware can only ever command 0 A. shim_config.h:19 documents an absolute law while main.cpp:150 implements an incremental one; sensor order, coil order and sign are defined nowhere. No .onnx or .pt file exists in either repo. The exported CNN takes a 64x64 map (the MCU would also need the 4096x16 reconstruction matrix) and costs 10.04 million multiply-accumulates per inference (32,872 parameters, matching RESULTS.md), which is 20.9 ms at one MAC per cycle on a 480 MHz Cortex-M7 and about 125 ms at 6 cycles per MAC, against under 1 ms in the BOM and under 500 us in DESIGN.md. The default CNN is trained on the 2D harmonic coil model (5 mT/A, mT-scale disturbances), not the 0.274 mT/A Biot-Savart loops. The LSQ path is 128 multiply-accumulates.

**Proposed fix.** Add a twin command that writes K (from the 3D coil model, or from a measured 16x8 sensor-response matrix) with sensor order, sign, units and a checksum as a generated header plus JSON. Add a small line protocol (read sensors, step a coil, upload K, run/stop, telemetry) and a host calibration tool. Make the header comment match the implemented law. Drop ONNX from the firmware scope, or keep it only with a measured int8 build time.

### Electronics and firmware 9: Ridge in the 3D shim study is mis-scaled: the published 76 % / 20 % / 4 % yields and the 89 % closed-loop figure are regularisation artefacts

- **Severity:** high. **Kind:** physics-error. **Effort:** S. **Confidence:** high.
- **Files:** `twin:scripts/real_3d_shimming_study.py:51-53`, `twin:scripts/real_3d_shimming_study.py:158-163`, `twin:src/nv_maser/model/lstsq_baseline.py:65-74`, `twin:docs/RESULTS.md:73-93`, `hardware:README.md`

**Evidence.** The Gram eigenvalues of the centred 3D coil basis are 9e-15, 2.8e-14, 1.15e-11, 1.17e-11, 6.9e-11, 1.7e-10, 1.7e-9, 2.1e-9 T^2/A^2, while ridge/num_coils = 1.25e-9. The per-mode shrink factors are therefore 0, 0, 0.009, 0.009, 0.05, 0.12, 0.58, 0.62: six of the eight shim modes are effectively switched off. Re-running the 50-build study: ridge 1e-8 reproduces the published 8.39 uT / 76 %, 15.63 uT / 20 %, 22.83 uT / 4 % exactly. Ridge 1e-10 gives 2.78 uT / 100 % for precision builds (max 0.82 A, 103 mW). Box-constrained least squares with |I| <= 1 A gives 2.68 uT / 100 %, 2.84 uT / 100 %, 3.30 uT / 98 % for the three tiers; with |I| <= 0.5 A it gives 100 % / 84 % / 56 %. In closed loop the same ridge makes the simulator's absolute mode re-solve a shrunk one-shot every tick (9.70 uT, 89 %), while the firmware's integrating law reaches 3.78-4.02 uT and 98.6-99.5 % in the identical scenario.

**Proposed fix.** Scale the ridge to the Gram spectrum (for example 1e-3 of the largest eigenvalue), or use truncated SVD with scipy.optimize.lsq_linear box bounds, and report yield against current limit. Update RESULTS.md and the hardware README table (168 ppm becomes about 54 ppm; yield at +-1 % sorting becomes about 100 % at 1 A). Carry the consequence into the driver spec: good shims need roughly 0.2-0.5 A rms per coil and 0.1-0.7 W of copper loss, not 18 mW.

### Electronics and firmware 10: Twin closed-loop model has zero transport delay, three unused timing parameters, and a sensor grid that cannot be built

- **Severity:** high. **Kind:** inconsistency. **Effort:** M. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/closed_loop.py:193-198`, `twin:src/nv_maser/physics/closed_loop.py:257`, `twin:src/nv_maser/config.py:731-735`, `twin:src/nv_maser/config.py:785-793`, `twin:src/nv_maser/physics/halbach_3d.py:109-112`, `twin:src/nv_maser/physics/feedback.py:46-57`, `hardware:pcb/shimming-controller/DESIGN.md:27`

**Evidence.** _step() accepts dt_disturbance_us and never uses it. sensor_bandwidth_hz and eddy_time_constant_us are read nowhere in src, scripts or tests, although the BiotSavartShimConfig docstring says the copper-wall eddy lag is modelled through the latter. The net field is scored against the same disturbance sample that was measured, so latency only shortens coil settling. HallSensorArray places 16 sensors at -2.4, -0.8, 0.8, 2.4 mm (1.6 mm pitch) in the diamond plane; the BOM part is a 3 x 3 x 1 mm QFN, so a 4x4 array needs at least 12 mm, and that volume is inside the dielectric puck and copper can where the diamond sits. DESIGN.md and shim_config.h repeat the +-2.4 mm grid. No carrier board exists in cad/ or pcb/.

**Proposed fix.** Sub-step the disturbance inside a control period. Add sample-and-hold with per-sensor sample times and a first-order eddy low-pass. Give sensors buildable 3D positions (outside the can or on the end-cap planes) with a magpylib response matrix, then re-derive K and re-check the claim that 16 sensors suffice. Delete or implement the unused fields.

### Electronics and firmware 11: INA240A2 with a 0.1 Ohm shunt saturates at about +-0.3 to +-0.5 A and cannot sense the +-1 A range

- **Severity:** high. **Kind:** bug. **Effort:** S. **Confidence:** high.
- **Files:** `hardware:bom/electronics/shimming_controller_bom.csv:6-7`, `hardware:pcb/shimming-controller/DESIGN.md:25`, `hardware:pcb/shimming-controller/DESIGN.md:40`

**Evidence.** 1 A x 0.1 Ohm x 50 V/V (the A2 gain) is +-5.0 V about mid-supply. The INA240 supply is 2.7-5.5 V and its output only swings to within 0.05-0.2 V of the rails, so it clips at about +-0.48 A on 5 V and +-0.31 A on the 3.3 V needed for the STM32H743 ADC pins. The inner-loop telemetry and any over-current check built on it would be blind above that. Minor: the BOM text says the shunt is 0.1 % but WSL2512R1000FEA is the 1 % part.

**Proposed fix.** Use INA240A1 (20 V/V) with a 50 mOhm shunt on 3.3 V (+-1.55 A range), or keep the A2 with a 20 mOhm shunt. Record the choice and the resulting ADC resolution in DESIGN.md, and add a one-line range assertion to a design-check script.

### Electronics and firmware 12: RF coil tune/match values do not match the coil at either Larmor frequency, and the BOM capacitors do not exist in that series

- **Severity:** high. **Kind:** bug. **Effort:** S. **Confidence:** high.
- **Files:** `hardware:pcb/rf-coil/generate_schematic.py:42-43`, `hardware:pcb/rf-coil/DESIGN.md:9-11`, `hardware:bom/electronics/rf_coil_bom.csv:2-3`

**Evidence.** The netlist is a series 2.2 nF into a shunt 6.8 nF across the coil. With DESIGN.md's own L = 0.85 uH and R = 0.25 Ohm the input impedance is 9.7 + 25.6j Ohm at 1.92 MHz (|S11| 0.73, 46 % of power accepted) and 142 - 265j Ohm at 2.13 MHz (|S11| 0.86). With Q = 80 it is |S11| 0.85 and 0.92; the best match anywhere from 1.5 to 2.6 MHz is 3 dB return loss. A 50 Ohm match needs about 7.5-8.0 nF and 400-610 pF at 1.92 MHz, and 6.1-6.5 nF and 320-490 pF at 2.13 MHz. The two frequencies are 209 kHz apart against a coil bandwidth near 24 kHz, so one fixed pair cannot serve both. DESIGN.md's numbers are self-inconsistent (wL/R = 41, not 80) and differ from the function it cites: compute_coil_properties at 1.92 MHz gives R_ac 0.107 Ohm, L 0.820 uH, Q 92. BOM: the ATC 100B series ends at 1000 pF, so 100B682 and 100B222 are not real parts; termination code T is tin over a nickel barrier, which is the magnetic option (TN is the non-magnetic code); voltage code 50 is 50 V, while a matched 10 W pulse puts 92-128 V peak and 6.3-8.8 A rms on the tank.

**Proposed fix.** Compute the two capacitor values in the generator from the twin coil model and the chosen frequency, and add a trimmer or varactor range to cover both magnets. Choose a non-magnetic series rated at least 500 V that reaches about 8 nF (for example paralleled 1 nF 100B parts with TN termination, or a larger-case non-magnetic porcelain part). Correct the DESIGN.md numbers and say L-network, not pi. Add a test that asserts |S11| below -15 dB at the design frequency.

### Electronics and firmware 13: Signal-chain frequency plan: the shared LO returns the signal to 2 MHz, not to baseband, and the LO drive is 8 dB short

- **Severity:** high. **Kind:** bug. **Effort:** M. **Confidence:** high.
- **Files:** `hardware:pcb/signal-chain/generate_schematic.py:77-78`, `hardware:pcb/signal-chain/DESIGN.md:7-13`, `hardware:bom/electronics/signal_chain_bom.csv:3-8`, `hardware:docs/SUBSYSTEMS.md:129-132`

**Evidence.** One net, LO_1468MHZ, drives both the up-converter pump and the down-mixer LO, so the mixer output is (f_LO + f_NMR) - f_LO = f_NMR = 1.92-2.13 MHz. DESIGN.md and the BOM call it baseband DC-50 kHz and digitise it with a single 1 MSPS ADS8860 (Nyquist 500 kHz), with no I/Q path. The ADE-25MH+ is a level-13 mixer (+13 dBm LO); the ADF4351 delivers at most +5 dBm, and one output is tied straight to two loads; the PA named in DESIGN.md has no BOM line. The LO is also documented as a constant: at B0 = 50.00 mT the NV line is 1468.75 MHz (1469.03 MHz at 49.99 mT), so a 1.4680 GHz LO puts the 1.92 MHz upper sideband at 1469.92 MHz, 0.9-1.2 MHz or about three linewidths off the gain line.

**Proposed fix.** Keep the shared LO (its phase noise then cancels) and digitise the 2 MHz IF with a 10 MSPS or faster ADC, or with deliberate bandpass sampling plus digital down-conversion. Alternatively add a second synthesiser and an I/Q demodulator with two ADC channels. Add an LO splitter and buffer. Define the LO as nu_minus(measured B0) minus f_NMR in the docs and in a small frequency-plan script with a test.

### Electronics and firmware 14: Noise budget: behind the +28 dB varactor stage the maser contributes 0.2 K of a 319 K system, and the chain gains about 3 % over an ordinary 2 MHz preamp

- **Severity:** high. **Kind:** physics-error. **Effort:** L. **Confidence:** high.
- **Files:** `hardware:pcb/signal-chain/DESIGN.md:3-10`, `hardware:docs/SUBSYSTEMS.md:42-43`, `hardware:docs/SUBSYSTEMS.md:113`, `twin:src/nv_maser/physics/up_conversion.py:459-516`

**Evidence.** Using the twin's own functions at 1.92 MHz: up-converter net gain 28.33 dB, noise temperature 18.5 K. System temperature for coil 300 K, varactor, maser (132 K, 20 dB), 0.5 dB post-amplifier is 318.7 K; the maser's share is 132 / 681 = 0.19 K, and removing the maser gives 318.5 K. A plain 0.5 dB noise-figure preamp on the same coil gives 335.4 K. The SNR ratio is 1.026 at 300 K and 1.084 with a 77 K coil (1.26 against a 1 dB preamp at 77 K). The coil's own thermal noise, 77-300 K, dominates any amplifier quieter than about 35 K, so the sub-10 K target in SUBSYSTEMS.md cannot translate into image SNR in this architecture. The twin's SNR table compares against a lossy passive mixer, never against a conventional preamp.

**Proposed fix.** Add a conventional-preamp row to every SNR table in the twin and state the result in SUBSYSTEMS.md and the README. Then choose where a quantum-limited amplifier actually pays: a cryogenic or superconducting coil in the sample-noise-limited regime, or the coil-free direct NV read-out path already modelled. Size the signal-chain board for that choice.

### Electronics and firmware 15: Cavity-to-NV tuning tolerances are 15 to 150 times too loose, and neither firmware nor twin regulates or scores the mean field

- **Severity:** high. **Kind:** physics-error. **Effort:** M. **Confidence:** high.
- **Files:** `hardware:assembly/phase1-maser-assembly.md:30`, `hardware:docs/plans/phase0-1-build-plan.md:75`, `hardware:docs/plans/phase0-1-build-plan.md:86`, `hardware:firmware/shimming-controller/src/main.cpp:144-151`, `twin:src/nv_maser/physics/maser_gain.py:120`

**Evidence.** Loaded cavity linewidths are 317 kHz (TiO2, Q_L 4632) and 694 kHz (SrTiO3, Q_L 2117); the NV linewidth is 318 kHz. The acceptance gates allow +-5 MHz (assembly guide) and +-50 MHz (build plan). At 5 MHz offset the TiO2 cavity response at the spin frequency is 0.1 % of on-resonance; at 1 MHz it is 2.5 %. N52 temperature coefficient -0.12 %/C moves B0 by 60 uT/C, which is 1.68 MHz/C. The K matrix has zero row sums (verified), so the firmware law cannot see a uniform shift. The twin's masing flag depends only on the field spread, so the stress test's 50 uT/s drift (2.8 MHz after 2 s) still scores as masing.

**Proposed fix.** Specify a cavity tuner with at least +-15 MHz range and 30 kHz resolution, and a commissioning step that tunes the cavity to the ODMR-measured line within about +-50 kHz. Add a field-frequency lock: the eight loops give 0.38 mT/A of uniform field (+-12.8 MHz at 1 A), driven from maser or ODMR frequency error. Add cavity-spin detuning to the twin's masing criterion and a magnet-temperature drift case to the stress test.

### Electronics and firmware 16: As documented, no NV axis lies along B0: a {100} or {111} plate with its thickness along the cavity axis resonates at 2.13 or 1.71 GHz, not 1.47 GHz

- **Severity:** high. **Kind:** physics-error. **Effort:** S. **Confidence:** high.
- **Files:** `hardware:docs/SUBSYSTEMS.md:139`, `hardware:docs/research/diamond-and-cavity-sourcing.md:14`, `twin:src/nv_maser/config.py:326-335`

**Evidence.** The Halbach field is transverse (+x) and SUBSYSTEMS.md puts the plate thickness along the cavity axis, so B0 lies in the plate plane. Diagonalising the ground-state Hamiltonian (D = 2.87 GHz, 28.025 GHz/T, 50 mT): field along the NV axis gives 1.4688 GHz. A {100} plate with in-plane field along [110] is 35.3 degrees off two axes and gives 2.129 GHz (2.720 GHz for [100]). A {111} plate is at best 19.5 degrees off and gives 1.707 GHz. The sourcing note offers only {100} or {111} faces. The twin assumes exact alignment through orientation_fraction = 0.25 and has no angle term. This is outside the electronics area but it sets the frequency every RF number here is built on.

**Proposed fix.** Specify a {110}-cut plate with an in-plane <111> direction set along +x (or a 35.3 or 54.7 degree wedge mount) in SUBSYSTEMS.md and the sourcing note, with an ODMR alignment step and tolerance in the assembly guide. Add the angle-dependent transition frequency to the twin so misalignment appears in its results.

### Electronics and firmware 17: All three SKiDL generators fail before emitting a netlist, and what they describe is a block diagram

- **Severity:** high. **Kind:** bug. **Effort:** L. **Confidence:** medium.
- **Files:** `hardware:pcb/shimming-controller/generate_schematic.py:18-88`, `hardware:pcb/shimming-controller/generate_schematic.py:140-148`, `hardware:pcb/rf-coil/generate_schematic.py:9-37`, `hardware:pcb/signal-chain/generate_schematic.py:9-57`, `hardware:README.md`

**Evidence.** All 15 template Part(...) calls give a name and pins but no library and no tool=SKIDL (checked by AST). In upstream SKiDL the constructor falls back to the default KiCad tool and then raises ValueError because there is neither a library entry nor a part definition; the scripts catch only ImportError. This is a static check against the upstream source: SKiDL is not installed on this machine and I did not install it, so the scripts were not executed. The README lists the command as the way to create a netlist. Beyond the crash: no footprints, no ERC() call, placeholder pin numbers (the MCU has pins 1-7; pad 1 of an LQFP-100 is PE2), the TCA9548A has one HALL_BUS pin and connector J3 has four pins for 16 sensors, and the INA240s, shunts, OPA4188s, LDOs, power connector and ISENSE nets listed in DESIGN.md are absent.

**Proposed fix.** Short term: pass tool=SKIDL to each template so the documented command runs, and add a CI job that runs all three scripts. Then replace the templates with KiCad library symbols and footprints using real pin maps, call ERC(), and check the netlist with kicad-cli in CI so the boards can move to layout.

### Electronics and firmware 18: Driver stage power: +-12 V OPA548s burn tens of watts to deliver about one watt into 0.42 Ohm, and the current limit is stated two ways

- **Severity:** medium. **Kind:** inconsistency. **Effort:** M. **Confidence:** high.
- **Files:** `hardware:pcb/shimming-controller/DESIGN.md:25-30`, `hardware:pcb/shimming-controller/DESIGN.md:41`, `hardware:bom/electronics/shimming_controller_bom.csv:5`, `hardware:AGENTS.md:107`

**Evidence.** The wound coils are 0.32 Ohm / 11.7 uH (twin BiotSavartShimConfig; the README already notes the board assumes 5 Ohm). With the shunt, 1 A needs 0.42 V. From +-12 V rails each OPA548 dissipates (12 - 0.42) x 1 = 11.6 W, 93 W for eight, plus 17 mA x 24 V = 0.41 W quiescent each (3.3 W total). At 0.55 A it is 6.5 W per channel, 52 W total. That is against a probe target under 100 W, for about 0.1-1.3 W of copper loss. AGENTS.md sets a limit under 500 mA per coil while the firmware and DESIGN.md allow 1 A; the corrected shim study (ridge finding) shows 0.5 A costs yield at looser magnet tolerances.

**Proposed fix.** Size the rails to the load: about +-2.5 to +-3.3 V with a low-voltage rail-to-rail power op-amp or a small class-D bridge per channel (the OPA548 needs at least +-4 V). State one current limit everywhere, chosen from the yield-against-current table. Add a per-rail power and heat table to DESIGN.md.

### Electronics and firmware 19: RF_50ohm net class width of 0.9 mm is about 29 Ohm on the standard 4-layer stackup named in the BOM

- **Severity:** low. **Kind:** inconsistency. **Effort:** S. **Confidence:** medium.
- **Files:** `hardware:pcb/signal-chain/signal-chain.kicad_pro:8`, `hardware:pcb/rf-coil/rf-coil.kicad_pro:8`, `hardware:bom/electronics/signal_chain_bom.csv:10`

**Evidence.** Hammerstad microstrip formula for a 0.9 mm trace over the 0.21 mm outer prepreg of a common JLCPCB 4-layer build (relative permittivity about 4.4) gives 29 Ohm; 50 Ohm needs about 0.4 mm. On a 1.6 mm two-layer board 0.9 mm would be 90 Ohm. A quarter-wave of 29 Ohm line (27 mm at 1.47 GHz) between cavity and amplifier presents a VSWR near 3, about 1.25 dB of mismatch loss ahead of the first amplifier. No stackup is recorded anywhere.

**Proposed fix.** Record the stackup in DESIGN.md and set the class width from it (or use grounded coplanar waveguide), then confirm with the fabricator's impedance calculator.

### Capabilities the reviewer proposed

- Firmware-in-the-loop twin. Compile the firmware control core for the host (a PlatformIO native environment) against register-level behavioural models: MLX90393 (gain and resolution tables, conversion timing, status bits, saturation, gain and offset drift), TCA9548A (per-mux channel state), DAC8568 (reference enable, power-on state by grade, clear code), INA240 and the current driver. Step it against the twin's 3D FieldEnvironment with a scheduler that accounts for I2C byte times and conversion delays. One pytest then shows whether the exact C++ holds the stress scenario and fails safe. Every firmware defect reported here (4.9 mT scale, mux collision, 22 ms scan, missing reference, rail on a bad sample) would have failed that test.
- Calibration, export and lock toolchain that replaces the absolute Hall law. (a) A twin command that writes the K matrix (truncated SVD or box-constrained, with sensor order, sign, units and checksum) as a generated header, plus a host tool and serial protocol for coil-step system identification, per-sensor gain/offset/baseline capture and K upload, tested against the simulator above. (b) An ODMR-linewidth autoshim in the twin, using the diamond itself as the homogeneity sensor for the static shim (odmr_simulator.py already exists). (c) A field-frequency lock that drives the uniform coil mode (0.38 mT/A, +-12.8 MHz range) from maser or ODMR frequency error, with cavity detuning and magnet temperature drift added to the masing criterion and stress test.
- Schematic-as-code carried to fabrication-level checks without hardware. Real KiCad symbols, footprints and pin maps in SKiDL, with ERC and kicad-cli netlist checks in CI and a generated pin header shared with the firmware so DESIGN.md, generator and firmware cannot drift. Alongside it, simulations of what the netlist implies: an ngspice model of the voltage-to-current stage into 0.32 Ohm / 11.7 uH (stability, compliance, dissipation, sense range); scikit-rf synthesis and tolerance Monte Carlo of the coil match at 1.92 and 2.13 MHz from the twin coil model; and a frequency-plan and cascade script (LO, IF, images, Friis noise, drive levels) generated from the BOM with assertions.

## Coherence between the two repositories

## Scope and method
Read-only audit of `twin:` (HEAD a24b08a) and `hardware:` (HEAD 2fbb9d8). Read both READMEs, hardware AGENTS.md, build plan, SUBSYSTEMS, assembly guide and every CAD/PCB/firmware/BOM/calibration file; twin ARCHITECTURE, CHANGELOG, RESULTS, ADR-014/033/034, all four research docs, default.yaml/config.py and the physics modules that carry shared parameters. Nothing in either repo was changed. "Computed" means a single-thread snippet (each under 30 s) run against the advance source; the scripts are `scratch:chk1.py` to `chk19.py` (temp folder, may be cleared).

Not verified: MLX90393 noise figures against the datasheet, exact T2* coefficients for a specific diamond, and the final shield attenuation (needs FEM).

## Verdict
Where the repos were last synchronised they agree: split-ring Halbach geometry, puck and shield dimensions, Marble blocks, gradient constants, RF coil, and the 3D reference field map (regenerating it from the twin reproduces the hardware .npz at 0.00 ppm rms). The incoherence is structural: the twin's `SimConfig`/`default.yaml` still describes the pre-ADR-033 placeholder device, the real design lives in script-only dataclasses, and hardware AGENTS.md names `default.yaml` as canonical. Three physics premises shared by both repos do not hold (findings 1 to 4 and 9).

## Shared parameters
| Parameter | Twin | Hardware | Status |
|---|---|---|---|
| Maser B0 | 0.05 T (default.yaml:10); 3D ideal 49.99 mT, sigma 3.11 µT | 50 mT; README 49.99; build plan and CAD 49.96 mT / 3.63 µT; firmware 0.050 | Stale 49.96. **Below the 102.4 mT level anti-crossing (finding 1)** |
| Maser frequency | nu-(50 mT) = 1.46875 GHz; `cavity_frequency_ghz` 1.47; 1.4699 in rf_rejection, gain_bandwidth_match, mixer_nonlinearity; presets solve to 1.4589 (TiO2) and 1.4794 (SrTiO3) | "1.47"; CAD headers "f0 = 1.4700"; tables 1.459/1.479; LO 1.468; BPF 1470 MHz | **Mismatch**: 20 MHz spread against 0.15 to 0.7 MHz linewidths |
| Halbach | default.yaml: 8 segments, R 7/15 mm, disabled; halbach_3d: 2x16 N52 3x3x15 mm, r_mid 20.51, gap 5.04, bore 38 mm, 32.4 g | CAD and CSV identical; build plan step 1 "R_in 7.0, R_out 15.0"; sourcing note "7 mm / 14 mm bore" | **Mismatch** (legacy values in canonical config and plan) |
| Uniformity limit | 11.36 µT sigma (227 ppm) over a 6x6 mm square, from `min_gain_budget` 0.5; calibration metric is peak-to-peak over r = 3 mm | under 100 ppm target; 11.4 µT gate; FORMAT.md under 100 ppm p-p shimmed, under 1000 bare | Metric mismatch; limit not derived |
| Yield and loop | 76/20/4 %; closed loop 89 %; 0.274 mT/A; 18 mW (coils at 16.5 mm) | README 76/20; plan, assembly, CAD, calibration, BOM: 98/36 %, 97 %, 0.354 mT/A, 16 mW | Stale, and a solver artefact (finding 5) |
| Cavity | CavityConfig 0.5 cm3, fill 0.01, "TE011, 12 mm bore"; TiO2 eps 85, tan d 5e-5, puck 15.45 x 16, shield r 16.5, OD 35; SrTiO3 eps 300, 3e-4, 6.885 x 10, shield 15, OD 32; V 1.96/0.32 cm3; fill 0.0023/0.0142 | CAD dimensions match; plan "TE011 OFHC cylinder"; assembly "30 mm ID" for TiO2 (is 33); BOM resonator is sapphire; bore 4.4 mm (docstring 3.2) | Mismatch |
| Cavity Q | `cavity_q` 10,000 documented as loaded, beta 1.0 (Q0 20,000); gain_bandwidth_match 30,000; presets Q0/QL 6,947/4,632 and 3,175/2,117 (beta 0.5) | Q0 >= 10,000 (AGENTS, SUBSYSTEMS, assembly); gate "Q_L >= 10,000"; boosted >= 100,000 with bandwidth >= 50 kHz | **Mismatch**: loaded vs unloaded; 1.47 GHz / 1e5 = 14.7 kHz |
| Diamond | 3x3x0.5 mm; 1e17 cm-3 (0.57 ppm); T2* 1 µs at every density; orientation 0.25, assumed aligned | about 10 ppm; sourcing 5 to 12; assembly 3 to 10; T2* >= 1 µs with [Ns] < 50 ppm; {100} or {111} plate | **Mismatch**: 18x density; spec self-contradictory; cut vs in-plane B0 |
| Spin linewidth | 318 kHz in thresholds; SpectralConfig default 8.65 MHz "for 10 ppm" | 318 kHz | Internal 27x |
| Pump | 2.0 W CW 532 nm, waist 1.5 mm, absorbed along 0.5 mm; Track 2 uses 100 W x 200 µs at 20 Hz | 3 W CW module, f = 30 mm lens; radial 2.4 mm ports; no pulsed source | Geometry mismatch; pulsed pump has no BOM |
| Shim coils | SimConfig: 8 polynomial patterns, 5 mT/A, radius 6 mm, 5 ohm / 100 µH; BiotSavart: 8 x 30-turn 10 mm loops at 16.5 mm, 0.32 ohm, 11.7 µH, 0.274 mT/A; +/-1 A | 8; r 15.5 mm (jig, assembly, BOM); 5 ohm / 100 µH (PCB spec, shim BOM, plan) vs 0.32 ohm (mech BOM); +/-1 A but AGENTS "< 500 mA"; TiO2 can radius 17.5 | **Mismatch** (README items 1, 2) |
| Field sensors | default 4; studies 16 on a +/-2.4 mm grid in the diamond plane, 100 nT, 1 kHz | 16 x MLX90393 (3x3 mm); firmware 0.15 µT/LSB (+/-4.9 mT), 19.2 ms per scan | **Mismatch** (finding 10) |
| Control loop | 1 kHz, 100 µs compute, 16-bit DAC | 1 kHz target, DAC8568; firmware >= 19.2 ms; AGENTS "ONNX Runtime Micro" (absent) | Mismatch |
| Shield and stray | default sphere r 15 mm (65.8 dB); study r 27 mm x 1 mm, 61.2 dB; ProbeConfig 50 dB; stray source 150 g dipole | can 54 mm ID x 1 mm, 82.7 g, 61.2 dB; imaging magnet 947 g; jig OD 52 vs 54 mm | **Mismatch**, plus saturation (finding 7) |
| Imaging magnet | default "barrel" (104 mT at 10 mm, 34 mT at 20 mm); Marble 45.12 mT at 15 mm, 947 g, 5,270 ppm over 6 mm | Marble; targets 50 mT, under 500 ppm over 10 mm, gradient "5 to 15 T/m" | Default mismatch; targets contradict each other |
| Larmor and LO | 2.129 MHz and LO 1.46777 GHz in rf_rejection; Marble gives 1.921 MHz | 1.92/2.13 MHz; LO 1.468 GHz; 6.8 nF x 0.85 µH = 2.09 MHz; same LO up and down, so IF is 1.92 MHz, not "DC to 50 kHz" | Mismatch |
| Target depth | config 20 mm; studies 15 mm measured from the magnet face, taken as the coil plane | "tissue 15 mm deep" | Definition: about 9 mm of stack-up ignored |
| Maser as amplifier | T_n 5 K default in snr_calculator, 132 K in the closed-loop run; gain 30 dB | under 10 K; >= 20 dB, "main signal advantage" | Mismatch (finding 9) |
| RF coil, gradients | r 15 mm, 5 turns, Q 80; Gx 1.33, Gy 10.13 mT/m/A | same | OK (gradient plate vs housing size already in README) |
| Minor | LNA 1 dB / 30 dB, ADC 14 bit, R_th 5.0 C/W, output -67.7 dBm | 0.5 dB / 22 dB, 16 bit, 3.1 C/W, "-69.5 dBm" | Minor or stale |

## The single biggest scientific risk
**Masing.** It is the operating point, and it is a no-go as designed rather than a risk. At 50 mT the NV levels are E(0) = 0, E(-1) = +1.469 GHz, E(+1) = +4.271 GHz (twin constants). Green light pumps into ms = 0, the lowest level, so the 1.47 GHz line absorbs. Inversion needs B0 above D/gamma = 102.4 mT; the same constants give 9.18 GHz at 430 mT, which is Breeze 2018. Keeping 1.47 GHz needs 154.86 mT.
- **Quantified in the twin?** No. There is no level-ordering or signed-population model, and ADR-014:124-132 asserts inversion with a table whose "upper lasing state" has the lower energy.
- **What settles it in software:** a 3-level Hamiltonian plus optical-cycle rate model returning signed population difference versus field and angle, then a rerun of magnet, shim and cavity at 154.86 mT. First pass, computed: 2x16 bars of 5.75 mm square, gap 5.72 mm, same 38 mm bore, 119 g, ideal sigma 7.9 µT; precision-tier yield 20/44/94 % at +/-0.25/0.5/1.0 A, so the shim coils need about 3x more authority.

**If that is fixed, threshold margin is next.** With the project's own linewidth figures for 10 ppm, the designed cavities sit at C of roughly 0.2 to 1.5, and the cavity must stay within about 0.2 MHz of the spins while build spread (1.7 MHz sigma), magnet temperature drift (1.68 MHz per degree C) and the presets (10 MHz off) are all larger. This is only partly quantified: cooperativity exists but with density-independent T2*, a 4x disagreement between the two threshold formulas, double-counted broadening and no detuning term.

**Imaging.** Whether it can image does not depend on whether it can mase. SNR at depth is set by the 300 K coil. The twin already computes 7.8 at 15 mm (3 mm voxels, 256 averages, 64-echo CPMG), but the maser's share of that is 0.007 %, and a plain 0.5 dB preamp at 2 MHz gives 7.6. The real imaging risks are the Marble field (5,270 ppm over 6 mm; 34,600 ppm over the 10 mm milestone sphere against a 500 ppm target), muscle SNR 0.66 at 10 mm for the Phase 9 protocol (needs 3), and 6.7 mT/m of switched gradient against about 40 mT/m of static gradient. These are quantified but hidden, because the milestone validators still run the superseded barrel magnet.

The sibling `nv-maser-emsec` (out of scope) shares the below-anti-crossing tuning table, yet its README already states the honest "+0.10 dB" amplifier result that the MRI repos lack.

## Roadmap: next and unfinished
- **Hardware** is in Phase 0 with two open exit steps, both physical: diamond and copper quotes, and sorting and mapping the first magnets (build plan:48-49). No part is built; the three boards have netlist scripts only; firmware has no calibration matrix; there is no laser enclosure or interlock design and no weight or power estimate. The README lists six file conflicts to settle before ordering.
- **Twin** has no roadmap file. Open items: 100 ppm target and Q0 target unmet; probe architecture draft awaiting physics review; `real_3d_shimming_study.py` crashes in its cavity section; CNN, PPO and MoDL results cannot be rerun; ten "not traced" figure changes in RESULTS; four deferred items in ADR-032 (two blocked on FEM data and field maps). Everything since 0.7.0 is unreleased, and ADR-033/034 have no changelog entry.
- Phase 0's own exit condition ("magnet design and signal predictions validated") is not met: risk closures R1, R2, R3, R6, R7 and R9 were made on parameters the redesign has replaced (50 mT barrel, Q = 30,000, 15 mm spherical shield, passive mixer) and were never re-run.

| # | Severity | Kind | Finding |
|---|---|---|---|
| 1 | critical | physics-error | B0 = 50 mT is below the NV ground-state level anti-crossing: the pumped 1.47 GHz line absorbs and cannot mase |
| 2 | high | physics-error | Maser threshold is computed three inconsistent ways, and the 11.36 uT 'masing limit' behind every yield figure is a free parameter |
| 3 | high | physics-error | Spin-cavity detuning is not modelled; cavity presets, per-build B0 spread and magnet temperature drift each exceed the linewidth by 5 to 30 times |
| 4 | high | physics-error | Cooperativity at 3 to 10 ppm NV assumes T2* = 1 us; with the project's own 10 ppm linewidth figures both cavities sit at or below threshold |
| 5 | high | bug | Headline 3D yields (76 % / 20 % / 4 %) are set by a hard-coded ridge = 1e-8, not by the magnet or the coils |
| 6 | high | inconsistency | The twin's canonical config is the superseded placeholder device; the real design lives in script-only dataclasses and nothing exports it to the hardware repo |
| 7 | high | physics-error | Stray-field case is 7x too weak and the mu-metal can saturates: '61.2 dB, 30 mT to 26 uT' does not survive the designed imaging magnet |
| 8 | high | inconsistency | Phase 2/4/9 'milestone closed' results run on the superseded barrel magnet with scalar reciprocity; on the hardware's Marble magnet Phase 2 and Phase 9 fail |
| 9 | high | inconsistency | In the twin's own best signal chain the maser contributes 0.007 % of the SNR; the 'main signal advantage' in both READMEs is not supported |
| 10 | high | inconsistency | Closed-loop shimming as simulated cannot be built: sensors sit inside the cavity, the Hall part clips at 4.9 mT, the firmware loop is 19x slower than assumed, and the simulator cannot tell |
| 11 | medium | inconsistency | Diamond crystal cut and pump path do not match the field geometry |
| 12 | medium | physics-error | Coil-free 'direct NV readout' assumes the diamond is 15 mm from the voxel and a 2 mT readout field; in the hardware it is about 100 mm away, inside the mu-metal can, beside a permanent 45 mT magnet |
| 13 | medium | docs | Superseded numbers remain in hardware build docs, BOMs, CAD notes, AGENTS.md and the twin changelog |

### Coherence between the two repositories 1: B0 = 50 mT is below the NV ground-state level anti-crossing: the pumped 1.47 GHz line absorbs and cannot mase

- **Severity:** critical. **Kind:** physics-error. **Effort:** L. **Confidence:** high.
- **Files:** `twin:docs/adr/ADR-014-maser-amplifier-magnetic-q-noise-temperature.md:120-132`, `twin:src/nv_maser/physics/nv_spin.py:14-17`, `twin:config/default.yaml:10`, `twin:config/default.yaml:54`, `twin:src/nv_maser/physics/halbach_3d.py:59-73`, `twin:docs/research/four_papers_analysis.md:264-273`, `hardware:AGENTS.md:104`, `hardware:docs/SUBSYSTEMS.md:31`, `hardware:docs/plans/phase0-1-build-plan.md:81`

**Evidence.** With the twin's own constants (D = 2.87 GHz, gamma_e = 28.025 GHz/T, H = D*Sz^2 + gamma_e*B*Sz) the levels at 50 mT are E(0) = 0, E(-1) = +1.469 GHz, E(+1) = +4.271 GHz. 532 nm pumping polarises into ms = 0, which is the LOWEST level, so the 0<->-1 line has more population in its lower state: net absorption (the regime used for NV microwave-mode cooling), not gain. |-1> drops below |0> only above B = D/gamma_e = 102.4 mT, where the line is at gamma_e*B - D. Cross-check with the same constants: 430 mT gives 9.18 GHz, the field and frequency of Breeze 2018; Jin 2015 specifies B above about 1028 G. Every NV maser in the twin's own literature matrix runs above the anti-crossing or uses microwave pi-pulse inversion at mK; the room-temperature L-band masers it cites (Wang, Long) are pentacene. ADR-014:124-132 asserts inversion with a self-contradictory table: 'ms=0, energy 0, upper lasing state' and 'ms=+1, energy D - gamma*B = 1.47 GHz, lower lasing state'. No module models level ordering or the sign of the population difference; pump_efficiency is defined as 'fraction of NVs inverted'. 50 mT is also 0.7 mT from the excited-state anti-crossing (D_es about 1.42 GHz gives 50.7 mT), where optical polarisation is most sensitive to misalignment (medium confidence on that secondary point). Computed in chk17.py.

**Proposed fix.** 1) Add a 3-level ground-state Hamiltonian (arbitrary field angle) plus an optical-cycle rate model that returns a signed population difference per transition; make every threshold function take it and report 'absorbing' when negative; add regression tests that 50 mT fails and 430 mT / 9.18 GHz passes. 2) Keep the 1.47 GHz cavity, LO and up-converter and move the maser magnet to (D + 1.47 GHz)/gamma_e = 154.86 mT. First pass with the existing magpylib model: 2x16 N52 bars 5.75 x 5.75 x 15 mm, r_mid 21.89 mm, gap 5.72 mm, same 38 mm bore, outer radius 24.8 mm (inside the 26 mm jig), 119 g, ideal sigma 7.9 uT; precision-tier yield with a bounded least-squares shim is 20/44/94 % at +/-0.25/0.5/1.0 A (100 % over the 3x3 mm diamond footprint at 1 A), so shim authority must rise about 3x. 3) Update ADR-014, both READMEs, SUBSYSTEMS, AGENTS, firmware NOMINAL_B0 and the Hall sensor choice (MLX90393 tops out near 50 mT). Record the alternatives in an ADR: pulsed inversion after pumping, or an L-band zero-field medium such as pentacene:p-terphenyl.

### Coherence between the two repositories 2: Maser threshold is computed three inconsistent ways, and the 11.36 uT 'masing limit' behind every yield figure is a free parameter

- **Severity:** high. **Kind:** physics-error. **Effort:** M. **Confidence:** high on the internal inconsistency (demonstrated); medium on which literature prefactor convention was intended.
- **Files:** `twin:src/nv_maser/physics/cavity.py:105-109`, `twin:src/nv_maser/physics/cavity.py:203-212`, `twin:src/nv_maser/physics/cavity.py:288`, `twin:src/nv_maser/physics/environment.py:343-347`, `twin:src/nv_maser/physics/maser_gain.py:124-142`, `twin:src/nv_maser/physics/phase1_validator.py:232-262`, `twin:docs/adr/ADR-014-maser-amplifier-magnetic-q-noise-temperature.md:104-116`, `hardware:docs/plans/phase0-1-build-plan.md:88`, `hardware:assembly/phase1-maser-assembly.md:37`

**Evidence.** (a) Computed: cooperativity / (Q_L/Q_m) = 4.000 exactly (default: C = 5.136 at gain_budget 1, Q_L/Q_m = 1.284). So 'C > 1' and 'Q_m < Q_L', presented in ADR-014 as two equivalent confirmations, put threshold a factor 4 apart; for the TiO2 cavity at 3 ppm C = 1.45 says masing while Q_m/Q_L = 1.38 says not. Cause: g0 = gamma_e*B_zpf omits the S=1 matrix element <0|Sx|-1> = 1/sqrt(2) (cavity.py:108-109), while Q_m carries sigma^2 = 0.5 and a further /2 (cavity.py:288). A Tavis-Cummings derivation gives C_true = C_code/2 = 2*Q_L/Q_m,code. (b) Inhomogeneous broadening is applied twice: N_eff is multiplied by gain_budget = Gamma_h/Gamma_eff (cavity.py:206-212) and the linewidth passed in is already Gamma_eff (environment.py:343-347). Computed C/C0 = 0.250 at gain_budget 0.5; it should be 0.5. (c) max_tolerable_b_std = Gamma_h*(1/b - 1)/gamma_e with b = min_gain_budget = 0.5 gives 11.36 uT and does not depend on cavity Q, mode volume, fill factor, NV density or pump. Consistent values for the default design would be 3.2 uT (Q_m criterion), 17.8 uT (corrected) or 47 uT (code C, single-counted): a 15x spread. Every yield number (76/20/4 %, 89 %) and the hardware gate 'at most 11.4 uT' hang on (c). Computed in chk1.py and chk15.py.

**Proposed fix.** One threshold function: C_eff = dp*N*gamma_e^2*sigma^2*mu0*hbar*Q_L*T2*/V_mode x Gamma_h/Gamma_eff x L(detuning), with sigma^2 = 1/2; define Q_m as Q_L/C_eff so the two criteria coincide by construction; delete min_gain_budget and derive sigma_B,max = Gamma_h*(C0 - 1)/gamma_e per cavity and diamond; add a property test 'C > 1 iff Q_m < Q_L'; reissue the yield tables per cavity and density.

### Coherence between the two repositories 3: Spin-cavity detuning is not modelled; cavity presets, per-build B0 spread and magnet temperature drift each exceed the linewidth by 5 to 30 times

- **Severity:** high. **Kind:** physics-error. **Effort:** M. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/cavity.py:101-126`, `twin:src/nv_maser/physics/environment.py:197-201`, `twin:src/nv_maser/physics/phase1_validator.py:98`, `twin:src/nv_maser/physics/phase1_validator.py:268-277`, `twin:src/nv_maser/physics/cavity_geometry.py:49-66`, `twin:src/nv_maser/physics/cavity_geometry.py:429-436`, `twin:src/nv_maser/calibration/field_map.py:323-331`, `hardware:cad/cavity/cavity_1470mhz_tio2.scad:3`, `hardware:cad/cavity/generate_cavity_cad.py:96-109`, `hardware:docs/plans/phase0-1-build-plan.md:86`, `hardware:assembly/phase1-maser-assembly.md:30`

**Evidence.** Computed: FieldEnvironment reports masing = True with C about 6.56 for B0 = 50, 49.5, 45, 30 and 155 mT (detuning from 1.25 MHz to 2.9 GHz). The default config is itself detuned: nu-(50 mT) = 1.46875 GHz against cavity 1.47 GHz is 1.25 MHz, or 8.5 cavity linewidths (147 kHz). Presets and CAD: the solver returns 1.4589 GHz (TiO2, r = 15.450 mm) and 1.4794 GHz (SrTiO3, r = 6.885 mm), which is -9.9 and +10.6 MHz, or 31 and 15 loaded linewidths, while the .scad headers say 'f0 = 1.4700 GHz'; tune_dielectric_radius gives 15.226 mm and 6.934 mm for 1.4700 GHz. The solver assumes a solid puck although the CAD drills a 4.4 mm bore (perturbation estimate about +2 %, about +30 MHz, for the 13.8 mm SrTiO3 puck; medium confidence). Over 50 precision builds the mean B0 has sigma = 60 uT = 1.69 MHz (span 8.1 MHz); standard tier 3.5 MHz. NdFeB at -0.12 %/C gives 60 uT/C = 1.68 MHz/C; the thermal model shifts B0 but the shift never reaches the gain. A variance-only shim moves the mean field by 52 uT rms (1.45 MHz). The Phase-1 gate accepts +/-50 MHz and compares the configured cavity frequency with itself; hardware gates are +/-50 MHz and +/-5 MHz; reference maps within 5 % (+/-70 MHz) are accepted. Separately, tune_dielectric_radius defaults r_shield_mm = 15.0, smaller than the TiO2 preset puck, which is the documented ValueError crash of real_3d_shimming_study.py section 4. Computed in chk5.py, chk13.py, chk19.py.

**Proposed fix.** Add L(d) = 1/(1 + (2d/(kappa + Gamma))^2), or the full frequency-pulling expression, to the threshold with d = |nu_NV(mean B) - f_cav(T)|. Add the dielectric temperature coefficient (TiO2 about +450 ppm/K, SrTiO3 about +1700 ppm/K) and the bore perturbation to cavity_geometry; retune the presets and regenerate the CAD. Make the shim a constrained least squares with a mean-field setpoint: the 8 loops give 94 and 67 uT/A of uniform field each, +/-457 uT (+/-12.8 MHz) in total, enough for a frequency-lock outer loop. Tighten the Phase-1 gate to |d| <= kappa/2. Default r_shield_mm to the preset value.

### Coherence between the two repositories 4: Cooperativity at 3 to 10 ppm NV assumes T2* = 1 us; with the project's own 10 ppm linewidth figures both cavities sit at or below threshold

- **Severity:** high. **Kind:** physics-error. **Effort:** S-M. **Confidence:** medium-high (exact coefficients are material-dependent; the internal inconsistency is certain).
- **Files:** `twin:scripts/real_3d_shimming_study.py:245-254`, `twin:src/nv_maser/config.py:292-300`, `twin:src/nv_maser/config.py:1060-1068`, `twin:docs/research/four_papers_analysis.md:123-124`, `twin:docs/research/four_papers_analysis.md:160`, `twin:docs/RESULTS.md:110-111`, `twin:README.md:62`, `hardware:README.md:69`, `hardware:docs/research/diamond-and-cavity-sourcing.md:12-16`, `hardware:bom/mechanical/maser_halbach_bom.csv:5`

**Evidence.** The cavity table varies only nv_density and hard-codes spin_linewidth_hz = 318_310 (script lines 246-253). The same repo's SpectralConfig default is 8.65 MHz FWHM 'for 10 ppm NV', and its literature table gives Gamma/2pi = 3.36 MHz for Kersten's 10 ppm sample (the 'T2 = 0.89 us, close' row compares a homogeneous T2 with T2*). Computed with the twin's functions at 10 ppm and gain_budget 0.575: TiO2 C = 5.54 becomes 0.52 (3.36 MHz) or 0.20 (8.65 MHz); SrTiO3 15.63 becomes 1.48 or 0.58; with a P1 + NV + 13C estimate of about 1.9 MHz, 0.93 and 2.62. Halve again for the matrix-element factor in the previous finding. validate_phase1_milestone on the real cavities: TiO2 passes only at 10 ppm with T2* = 1 us; SrTiO3 at 10 ppm passes at 0.33 us and fails at 0.095 us; at the default 0.57 ppm both fail (C = 0.27 and 0.77). The hardware spec asks for 10 ppm NV- with [Ns] < 50 ppm and T2* >= 1 us, which are mutually exclusive (about 101 kHz per ppm of P1 gives roughly 0.2 us at 50 ppm). At 10 ppm the twin's own depth-resolved pump gives a 15:1 front-to-back ratio and 1.1 W of heat in 4.5 mm3. Computed in chk13.py, chk14.py, chk15.py.

**Proposed fix.** Derive T2* instead of setting it: 1/T2* = A_N*[N] + A_NV*[NV] + 13C + strain (Bauch et al., PRB 102, 134210), with [N] and 13C fraction as config fields. Enable the depth-resolved pump by default above 1 ppm. Recompute the cavity table as a density sweep and pick the density that maximises C (expected optimum well below 10 ppm unless the material is 12C-enriched with high conversion). Rewrite the diamond spec and BOM line to a consistent set.

### Coherence between the two repositories 5: Headline 3D yields (76 % / 20 % / 4 %) are set by a hard-coded ridge = 1e-8, not by the magnet or the coils

- **Severity:** high. **Kind:** bug. **Effort:** S. **Confidence:** high.
- **Files:** `twin:scripts/real_3d_shimming_study.py:51-53`, `twin:scripts/real_3d_shimming_study.py:158-163`, `twin:scripts/halbach_tolerance_study.py:61-66`, `twin:src/nv_maser/model/lstsq_baseline.py:38-76`, `twin:docs/RESULTS.md:73-81`, `twin:docs/RESULTS.md:219-234`, `twin:README.md:60`, `hardware:README.md:66-67`, `hardware:README.md:84`, `hardware:docs/plans/phase0-1-build-plan.md:21-24`

**Evidence.** I reproduced the published numbers first (precision tier: 98.0 % at coil radius 15.5 mm, 76.0 % at 16.5 mm, median 8.39 uT, 18 mW, max current 0.26 A). The ridge term lambda/8 = 1.25e-9 T^2/A^2 is the same size as the coil Gram entries, so the solver leaves error uncorrected while using a quarter of the allowed current; the 2D study uses ridge = 0.0. Replacing it with scipy.optimize.lsq_linear bounded to +/-I_max on the same 50 builds per tier, at 16.5 mm: precision 100 % (median 2.68 uT, p95 3.00), standard 100 % (2.83 uT), budget 98 % (3.30 uT) at +/-1 A, at 0.5 to 1.3 W median coil power. Precision stays 100 % at +/-0.25 A (111 mW). At 18.3 mm, outside the 35 mm TiO2 can: precision 100 % at +/-0.5 A, standard 100 % at +/-1 A. So the '98 % fell to 76 % because the coils moved 1 mm' account, the 'TiO2 leaves no room for the shim coils' conflict and the '168 ppm typical, 100 ppm target not met' row are solver artefacts; the model reaches about 54 ppm. The real trade-off is 0.1 to 1 W of coil heat next to magnets that shift 1.68 MHz per degree C. Computed in chk6.py, chk10.py, chk11.py.

**Proposed fix.** Give LeastSquaresShimmer a bounded (QP) mode with an explicit current or power budget and keep the ridge only for parity with the neural controllers. Use the same solver in the 2D and 3D studies and report yield against I_max and against total power. Regenerate RESULTS, both READMEs and the hardware docs. Add a regression test that the bounded residual is never worse than the ridge residual.

### Coherence between the two repositories 6: The twin's canonical config is the superseded placeholder device; the real design lives in script-only dataclasses and nothing exports it to the hardware repo

- **Severity:** high. **Kind:** inconsistency. **Effort:** M-L. **Confidence:** high.
- **Files:** `twin:config/default.yaml:13-23`, `twin:config/default.yaml:43-47`, `twin:config/default.yaml:59-81`, `twin:src/nv_maser/physics/halbach_3d.py:59-146`, `twin:src/nv_maser/physics/cavity_geometry.py:49-96`, `twin:src/nv_maser/physics/coils.py:63-112`, `twin:scripts/real_3d_shimming_study.py:155-156`, `twin:scripts/train_sensor_controller.py:73`, `hardware:AGENTS.md:13`, `hardware:README.md:111-117`, `hardware:pcb/shimming-controller/DESIGN.md:20-30`, `hardware:firmware/shimming-controller/include/shim_config.h:17-23`, `hardware:docs/plans/phase0-1-build-plan.md:58`, `hardware:docs/plans/phase0-1-build-plan.md:66-67`

**Evidence.** default.yaml / SimConfig: Halbach disabled (flat 50 mT), 8 segments at R 7/15 mm; 8 polynomial 'coils' at 5 mT/A (18x the 0.274 mT/A of the physical loops), 5 ohm / 100 uH; cavity Q = 10,000 (documented as loaded, beta 1), V = 0.5 cm3, fill 0.01, 'TE011 in 12 mm bore'; NV 0.57 ppm; 4 sensors. The designed device (2x16 split ring, 0.32 ohm loops at 16.5 mm, TE01-delta pucks with Q_L 4,632 / 2,117, V 1.96 / 0.32 cm3, fill 0.0023 / 0.0142, Marble magnet) exists only as frozen dataclass defaults and is injected by monkey-patching in two scripts. train, evaluate, serve, export, the RL environment and the API never see it. So the ONNX controller the hardware README lists as a twin deliverable is trained for coils that do not exist and expects a 64x64 map the hardware cannot measure, and the firmware needs an 8x16 matrix 'exported from halbach_3d + HallSensorArray' for which the twin has no exporter (grep finds none). Hardware AGENTS.md:13 names default.yaml the canonical parameter values; build plan steps 1 and 2 and the PCB spec ('matched to default.yaml': 5 ohm, 100 uH) copy the stale values faithfully. Quantities with three or more live values: cavity Q, maser frequency, coupling beta, thermal resistance, default imaging magnet, target depth (see the table in the summary).

**Proposed fix.** 1) Add config/hardware_v1.yaml as the single source: promote SplitHalbach3DConfig, BiotSavartShimConfig, DielectricCavityConfig and MarbleMagnetConfig into SimConfig, have FieldEnvironment build the base field and influence matrix from them, and keep default.yaml as an explicitly named legacy synthetic profile. 2) Add `python -m nv_maser export-hardware` producing spec.json (all shared parameters plus a provenance hash), shim_matrix.h (8x16 K, sensor order, units) and a CAD parameter JSON that the hardware generate_*.py scripts read. 3) Add a consistency check (hardware CI, or a twin test given the hardware path) that diffs spec.json against CAD headers, firmware constants, BOM notes and README tables. 4) Point AGENTS.md at the spec instead of default.yaml.

### Coherence between the two repositories 7: Stray-field case is 7x too weak and the mu-metal can saturates: '61.2 dB, 30 mT to 26 uT' does not survive the designed imaging magnet

- **Severity:** high. **Kind:** physics-error. **Effort:** M. **Confidence:** high (moment ratio, field values and saturation arithmetic computed; FEM needed for the final attenuation).
- **Files:** `twin:src/nv_maser/physics/disturbance.py:75-81`, `twin:src/nv_maser/physics/disturbance.py:84-145`, `twin:src/nv_maser/physics/shielding.py:98-101`, `twin:scripts/real_3d_shimming_study.py:140-150`, `twin:docs/RESULTS.md:85`, `hardware:docs/SUBSYSTEMS.md:68`, `hardware:docs/plans/phase0-1-build-plan.md:36-40`, `hardware:bom/mechanical/maser_halbach_bom.csv:9`, `hardware:cad/probe-housing/generate_probe_housing.py:23-37`

**Evidence.** The stress test injects a point dipole of 2.0e-5 m3 (150 g), Br 1.3 T, 20.7 A.m2, oriented along z and placed 50 mm to the side in the diamond plane (16.6 mT unshielded, 14.5 uT after 61.2 dB). The designed Marble magnet is 947 g, 1.26e-4 m3, Br 1.45 T, 145.8 A.m2 (7.04x), magnetised along x, and the housing stacks the maser can directly behind it. magpylib on the actual three-block geometry gives 58 / 39 / 27 mT at 70 / 80 / 91 mm behind the magnet face, along the maser's own B0 axis, with dBx/dz of 2.5 / 1.5 / 0.9 mT/mm. Wall flux density for the modelled sphere is about 1.5*B*R/t = 1.2 T at 30 mT and 2.4 T at 58 mT (a cylinder is worse, about 2*B*R/t), against roughly 0.75 to 0.8 T saturation for ASTM A753 Type 4. The assumed permeability of 50,000 therefore holds only below about 10 mT ambient for this 27 mm / 1 mm shell. shielding.py has no saturation term. Also unmodelled, because magpylib has no soft iron: the can's effect on the Halbach's own field 5 mm away, and its roughly 6 A.m2 induced moment disturbing the imaging sweet spot about 100 mm away at the order of 1 mT. Computed in chk12.py.

**Proposed fix.** In shielding.py return the wall flux density and derate or raise when it exceeds B_sat for the material. Compute the incident field from build_marble_single_sided_magnet at the housing geometry instead of the dipole default. Evaluate a two-layer shield (outer low-carbon steel or 50 % NiFe to carry flux, inner mu-metal), a bucking magnet and a larger separation with an open FEM tool (FEMM axisymmetric or Elmer 3D) that includes both magnets, and feed the resulting residual field map, not a scalar dB, into the closed loop. Update SUBSYSTEMS, the BOM and the housing.

### Coherence between the two repositories 8: Phase 2/4/9 'milestone closed' results run on the superseded barrel magnet with scalar reciprocity; on the hardware's Marble magnet Phase 2 and Phase 9 fail

- **Severity:** high. **Kind:** inconsistency. **Effort:** S-M. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/phase4_validator.py:344-358`, `twin:src/nv_maser/physics/phase9_validator.py:290-315`, `twin:src/nv_maser/physics/depth_profile.py:140`, `twin:src/nv_maser/physics/depth_profile.py:183-189`, `twin:src/nv_maser/config.py:1135-1142`, `twin:src/nv_maser/physics/single_sided_magnet.py:632`, `twin:CHANGELOG.md:159-224`, `twin:docs/adr/ADR-033-3d-magnetostatics-dielectric-cavity-and-vector-reciprocity.md:22-24`

**Evidence.** Computed. With defaults (barrel magnet, spiral coil, use_vector_reciprocity = False): Phase 4 closed = True (max SNR 20.75) and Phase 9 closed = True (fat 20.3, muscle 3.3), the figures in the CHANGELOG. The same geometry with the physical B1-perpendicular-to-B0 projection gives SNR = 0.000 at every depth, as ADR-033 item 4 states. The default barrel also gives 147 / 104 / 59 / 34 mT at 5 / 10 / 15 / 20 mm against a target of 50 mT at 20 mm, and fails its own sweet-spot milestone. With the hardware design (magnet_type = 'marble'): Phase 9 closed = False (fat 3.62, muscle 0.66 against a threshold of 3.0); the sweet-spot milestone fails with 34,600 ppm over the specified 10 mm sphere against 500 ppm, and b0_pass is False only because line 632 compares the signed -45.1 mT with +50 mT. Phase 4 still passes (max SNR 4.5 at shallow depth). Computed in chk3.py and chk4.py.

**Proposed fix.** Default the validators to the hardware profile (Marble plus vector reciprocity). Use the field magnitude in b0_pass. Add the real stack-up offset (housing wall, gradient plate, coil board) between magnet face and skin. Re-baseline the CHANGELOG and ADR-026 to 028 claims and mark Phase 2 and Phase 9 open. Add a test that barrel plus spiral under vector reciprocity yields zero, so a scalar default cannot return.

### Coherence between the two repositories 9: In the twin's own best signal chain the maser contributes 0.007 % of the SNR; the 'main signal advantage' in both READMEs is not supported

- **Severity:** high. **Kind:** inconsistency. **Effort:** S. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/snr_calculator.py:337-367`, `twin:src/nv_maser/physics/snr_calculator.py:392-409`, `twin:src/nv_maser/physics/up_conversion.py:497-516`, `twin:docs/RESULTS.md:136-147`, `twin:docs/research/handheld-maser-probe-architecture.md:642`, `twin:docs/research/handheld-maser-probe-architecture.md:715-736`, `twin:docs/research/portable-mri-design-review.md:201-203`, `twin:docs/research/four_papers_analysis.md:47`, `twin:README.md:21`, `hardware:README.md:33-34`, `hardware:docs/SUBSYSTEMS.md:42-43`

**Evidence.** Computed with compute_snr_budget (Marble magnet, muscle, 15 mm, 3 mm voxel, 256 averages, 64-echo CPMG, varactor up-converter): SNR 7.797 at T_sys 318.48 K, made of 300 K coil, 18.5 K varactor tank loss and 5 K / 680 from the maser; true_chain_advantage_db = +0.71 dB against a 1 dB-NF amplifier. Replacing the maser with the BOM's own TQP3M9037 (35 K) after the varactor gives 318.53 K, an SNR ratio of 0.99993. Removing both up-converter and maser and using a 0.5 dB-NF preamp at 2 MHz gives SNR 7.60; at 0.2 dB, 7.86, which is better than the full chain. The maser noise temperature assumed is 5 K 'from Wang 2024' (snr_calculator.py:347-348), while the same repo records Wang's measured 172 K and its own closed-loop end state 132 K; the designed cavities give 115 K (TiO2) and 33 K (SrTiO3) at 10 ppm by the same formula; the hardware target is under 10 K. The project's own design review already says 'only 10 %... this is concerning' and recommends a different value proposition. The linked architecture draft's SNR section is also wrong by about 1e4 in M0 (1.69e-8 A/m; the code and the textbook value at 50 mT are 1.55e-4 A/m) and then recovers with factors that are not SNR gains (coil Q 2x, ML denoising 3 to 5x, compressed sensing 2 to 3x). Computed in chk2.py.

**Proposed fix.** Add a test-locked 'maser value-add' table to RESULTS: full chain, maser removed, direct preamp, each at 300 K, 200 K and 77 K coil temperature. Take the default maser noise temperature from compute_maser_noise_temperature for the active cavity. Correct section 8 of the architecture draft from the code. Restate the README claims. Then record an explicit ADR decision: the imaging path is coil plus conventional or varactor preamp, and the maser is a separate research track.

### Coherence between the two repositories 10: Closed-loop shimming as simulated cannot be built: sensors sit inside the cavity, the Hall part clips at 4.9 mT, the firmware loop is 19x slower than assumed, and the simulator cannot tell

- **Severity:** high. **Kind:** inconsistency. **Effort:** M-L. **Confidence:** high (arithmetic from firmware and twin sources; MLX90393 noise not rechecked against the datasheet).
- **Files:** `twin:src/nv_maser/physics/feedback.py:46-57`, `twin:src/nv_maser/physics/closed_loop.py:193-261`, `twin:src/nv_maser/physics/disturbance.py:220-229`, `twin:src/nv_maser/physics/disturbance.py:255-262`, `twin:config/default.yaml:68-76`, `hardware:firmware/shimming-controller/src/main.cpp:64-102`, `hardware:firmware/shimming-controller/src/main.cpp:144-152`, `hardware:firmware/shimming-controller/include/shim_config.h:8-15`, `hardware:pcb/shimming-controller/DESIGN.md:27-30`, `hardware:bom/electronics/shimming_controller_bom.csv:5`, `hardware:bom/electronics/shimming_controller_bom.csv:8`

**Evidence.** The twin places 16 sensors on a +/-2.4 mm grid (1.6 mm pitch) in the diamond plane, with 100 nT noise at 1 kHz. The hardware uses 16 MLX90393 in 3x3 mm packages, which cannot sit at 1.6 mm pitch, and that plane is inside the dielectric puck and copper can. The firmware scales raw counts by 0.15 uT/LSB, so a signed 16-bit word spans +/-4.9 mT and a 50 mT field clips; any range that holds 50 mT needs at least 1.5 uT/LSB, 15x the simulated noise. Each sensor is read after delayMicroseconds(1200), 16 in series, so one loop takes at least 19.2 ms against CONTROL_PERIOD_US = 1000. The error term subtracts NOMINAL_B0 from an absolute Hall reading, which needs about 10 ppm absolute accuracy. The drivers (OPA548 on +/-12 V) and BOM assume 5 ohm / 100 uH coils; the wound coils are 0.32 ohm, so about 11.6 W drops in each op-amp at 1 A. The twin cannot evaluate any of this. Running its stress test at the firmware's 19.2 ms period gives 99.0 % 'masing' against 89.0 % at 1 kHz, because transient spawn probability uses a fixed dt_approx = 1e-3 per call (19x fewer transients at the slower rate), the field is scored at the same instant it is sensed, and hum and DC drift are spatially uniform so they never change the standard-deviation metric. Raising sensor noise 15x changes nothing (89.0 %). Computed in chk18.py.

**Proposed fix.** Twin: a sensor model with explicit geometry (ring on the bore liner outside the can), range, LSB, noise against conversion time and per-sensor latency; a harmonic-extrapolation estimator; zero-order-hold scoring between updates; Poisson transients drawn as event times; spatially structured hum. Also evaluate the sensor that is physically at the diamond, namely ODMR linewidth or maser output (odmr_simulator.py exists), with extremum-seeking shimming. Hardware: choose the sensing strategy from that study; set rails and driver topology for 0.32 ohm; trigger conversions in parallel.

### Coherence between the two repositories 11: Diamond crystal cut and pump path do not match the field geometry

- **Severity:** medium. **Kind:** inconsistency. **Effort:** M. **Confidence:** high on the crystal geometry; medium on the optical loss numbers.
- **Files:** `hardware:docs/research/diamond-and-cavity-sourcing.md:14-15`, `hardware:docs/SUBSYSTEMS.md:139`, `hardware:cad/cavity/cavity_1470mhz_tio2.scad:19-21`, `hardware:cad/cavity/cavity_1470mhz_tio2.scad:28-34`, `hardware:cad/cavity/generate_cavity_cad.py:14`, `hardware:cad/cavity/generate_cavity_cad.py:79-84`, `twin:src/nv_maser/config.py:326-336`, `twin:src/nv_maser/config.py:465-472`, `twin:config/default.yaml:55-57`

**Evidence.** The Halbach field is transverse (x); the cavity axis and the plate normal are z ('thickness along the cavity axis'), so B0 lies in the plate plane. A {100} plate has its <111> axes 35.3 degrees out of plane and a {111} plate 19.5 degrees out of plane; only a {110} plate has <111> in plane. The sourcing note recommends {100} or {111} and says {111} aligns 'directly', which is true only for B0 along the normal, where the TE01-delta magnetic field would be parallel to the NV axis and not couple. The twin assumes perfect alignment (orientation_fraction 0.25). Pump: the twin absorbs along the 0.5 mm thickness with a 1.5 mm waist on the 3x3 mm face, which is an axial beam. The CAD provides radial 2.4 mm ports at the midplane and the puck has no radial hole, so the beam crosses 13 mm of TiO2 (index about 2.7, roughly 20 % Fresnel loss per face; a sintered ceramic is opaque) and meets the 0.5 mm edge. The geometric overlap of a 1.5 mm-waist beam with a 0.5 mm slab is erf(0.236) = 26 %, and at 10 ppm the absorbance along 3 mm is about 16, so only the first 0.3 mm or so is pumped. The generator docstring says a 3.2 mm bore; the code drills 4.4 mm.

**Proposed fix.** Specify a {110} plate, or a 35.3 degree wedge mount for a {100} plate, and model misalignment in the twin (transverse-field mixing matters most near the anti-crossings). Move the optical port to the end-cap axis, where the TE01-delta electric field and wall current vanish, with the beam along z as the twin assumes; or add a radial bore and model it. Add pump overlap and Fresnel terms to optical_pump.py.

### Coherence between the two repositories 12: Coil-free 'direct NV readout' assumes the diamond is 15 mm from the voxel and a 2 mT readout field; in the hardware it is about 100 mm away, inside the mu-metal can, beside a permanent 45 mT magnet

- **Severity:** medium. **Kind:** physics-error. **Effort:** S. **Confidence:** high.
- **Files:** `twin:src/nv_maser/physics/direct_nv_readout.py:202-234`, `twin:src/nv_maser/physics/direct_nv_readout.py:271-290`, `twin:docs/RESULTS.md:169-178`, `twin:docs/adr/ADR-034-breakthrough-quantum-matched-mri-and-superradiant-twin.md:29-31`, `hardware:docs/SUBSYSTEMS.md:82`, `hardware:assembly/phase1-maser-assembly.md:59-61`, `hardware:cad/cavity/README.md:14`

**Evidence.** b_sig = mu0*m/(2*pi*d^3) with d = depth_mm (15 mm): the voxel-to-coil distance is reused as the voxel-to-diamond distance (lines 233-234). In the housing the diamond is at least 15 mm plus the 43 mm magnet plus 35 to 50 mm, about 90 to 110 mm from the voxel, so the field there is (100/15)^3, about 300x or 50 dB, smaller, before the 1 mm mu-metal can whose purpose is to attenuate external fields. The comparison coil keeps d = 15 mm. The default readout field of 2 mT (85 kHz), used in assembly step 4.4, cannot be set because the Marble magnet is a 45 mT permanent magnet. The 0.35 T pre-polarising pulse at 15 mm depth needs about 2e4 ampere-turns, of order 10 kW in a 6 cm coil, against a total budget under 100 W.

**Proposed fix.** Add an explicit sensor position and a shield transfer function to evaluate_direct_nv_vs_coil. If the result is the expected deficit of about 50 dB, mark Track 4 as not applicable to this housing and remove the slotted-silver cavity variant and assembly step 4.4 from the build path, or redesign with the diamond at the probe face, which conflicts with the Halbach and cavity.

### Coherence between the two repositories 13: Superseded numbers remain in hardware build docs, BOMs, CAD notes, AGENTS.md and the twin changelog

- **Severity:** medium. **Kind:** docs. **Effort:** S-M. **Confidence:** high.
- **Files:** `hardware:docs/plans/phase0-1-build-plan.md:19-24`, `hardware:docs/plans/phase0-1-build-plan.md:58`, `hardware:docs/plans/phase0-1-build-plan.md:66-75`, `hardware:docs/plans/phase0-1-build-plan.md:86-89`, `hardware:assembly/phase1-maser-assembly.md:12-13`, `hardware:assembly/phase1-maser-assembly.md:26-31`, `hardware:cad/maser-halbach/README.md:11-15`, `hardware:cad/cavity/README.md:12-13`, `hardware:calibration/README.md:10-24`, `hardware:calibration/FORMAT.md:115-129`, `hardware:bom/mechanical/maser_halbach_bom.csv:4-9`, `hardware:AGENTS.md:36`, `hardware:AGENTS.md:86-87`, `hardware:AGENTS.md:104-109`, `twin:CHANGELOG.md:7-28`, `twin:docs/ARCHITECTURE.md:277-303`, `twin:pyproject.toml:3`

**Evidence.** Hardware still carries 98 % / 36 % / 97.0 % / 0.354 mT/A / 16 mW / 49.96 mT / 3.63 uT / 15.5 mm, where the twin now gives 76 / 20 / 89 / 0.274 / 18 / 49.99 / 3.11 / 16.5. Phase-1 steps still give an R 7/15 mm jig and 5 ohm / 100 uH / 6 mm coils. The plan says 'TE011 OFHC copper cylinder, Q0 >= 10,000' and gates on 'Q_L >= 10,000' against TE01-delta pucks at 6,947/4,632 and 3,175/2,117; '-69.5 dBm' against -67.7 dBm. The cavity README attributes C = 5.54 at 10 ppm and '3.58 to 17.33' to SrTiO3 (twin: 15.63; 5.54 is TiO2). The calibration README compares measurements with the 2D 7 mm-bore reference, and FORMAT.md with a flat field, since SimConfig() has the Halbach disabled. 'Uniformity ppm' is peak-to-peak over a 3 mm circle in the calibration API but a standard deviation over a 6 mm square in the masing limit, and the diamond is 3x3 mm, so 'under 100 ppm' and 'under 227 ppm' are not comparable; the primary 3D reference map (1,646 ppm p-p) fails FORMAT.md's own 'under 1,000 ppm bare' target. The BOM resonator line is sapphire; the jig is 52 mm in one place and 54 mm in another, for a 54 mm ID can. AGENTS.md has a 500 mA coil limit (design is 1 A), FreeCAD/Fusion (actual OpenSCAD), a cad/halbach path, MCU still to be decided, ONNX Runtime Micro, and phases 0 to 8 (README has 0 to 9). Twin: the CHANGELOG has no entry for ADR-033/034 and still states that an 8-segment magnet cannot be shimmed and 62 to 82 %; the ARCHITECTURE config tree omits calibration and names fields that do not exist; pyproject says 0.1.0, the changelog 0.7.0 and the API 1.0.0. SUBSYSTEMS targets contradict each other (Q-boost of 100,000 or more implies 14.7 kHz bandwidth against a 50 kHz target; sweet spot under 500 ppm against a built-in gradient of 5 to 15 T/m).

**Proposed fix.** Generate every table from the exported spec proposed in the canonical-config finding and delete hand-typed numbers. Adopt one uniformity definition (standard deviation over the diamond footprint, with peak-to-peak for information). Cut a release and write the ADR-033/034 changelog entry. Rewrite AGENTS.md from the README.

### Capabilities the reviewer proposed

- Operating-point solver that settles 'can it mase' in software: a signed NV level and optical-pumping model (3-level ground state at arbitrary field angle plus optical-cycle rates) feeding one unified threshold that includes spin-cavity detuning, a density-dependent linewidth (P1, NV-NV, 13C) and the correct S=1 matrix element, coupled to the TE01-delta cavity solver (with bore perturbation and dielectric temperature coefficient). Output: maps of threshold margin over B0, NV and N density, cavity material and Q, pump power and misalignment. Validate against Breeze 2018 (430 mT, 9.2 GHz) and the absorbing regime below 102.4 mT. First deliverable is the above-anti-crossing 154.86 mT redesign: magnet re-optimisation in the same 38 mm bore, bounded power-aware shim yield, and required coil authority.
- Stay-masing co-simulation: one closed loop that combines thermal drift (magnet at 1.68 MHz per degree C at 50 mT, dielectric frequency drift, pump and coil heat through the existing two-node thermal ODE), a constrained shim that holds both homogeneity and mean field (frequency lock), zero-order-hold timing with event-time disturbances, and realistic sensing options compared head to head: a Hall ring outside the copper can with harmonic extrapolation against ODMR-linewidth or maser-output extremum seeking using the existing odmr_simulator. Stray field and shielding come from saturation-aware FEM maps of the real Marble magnet and can, not a scalar dB. Output: fraction of time above threshold through warm-up and a scan, and the sensor, actuator and thermal specs that follow.
- Twin-to-hardware contract with an honest imaging budget: a hardware profile YAML wired through SimConfig and FieldEnvironment; an `export-hardware` command that writes spec.json, the firmware shim matrix header and CAD parameters consumed by the hardware generator scripts; a drift check that fails when CAD headers, firmware constants, BOM notes or README tables diverge from the spec; calibration format v2 with vector field, per-coil influence maps and sensor positions. On top of it, a test-locked report of SNR at depth for the full chain, the chain with the maser removed and a direct preamp, plus Phase 2/4/9 validators run on the Marble magnet with the real stack-up offsets, so README claims are generated rather than typed.
