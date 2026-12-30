# Adversarial verification of the maser-magnet and system memos (key: _verify_magnet_system)

Design-basis panel, 2026-12-29. Branch `advance/2026-12-28`. Both repositories were read only; all work is new files in `docs/design-basis/research/_verify_magnet_system.md` and `studies/design_basis/_verify_magnet_system/`.

Memos under review: `docs/design-basis/research/maser_magnet.md` (studies in `studies/design_basis/maser_magnet/`, "MM" below) and `docs/design-basis/research/system.md` (studies in `studies/design_basis/system/`, "SYS" below).

Tags: **(L)** read by me in the primary text listed in section 7, **(M)** computed by a script of mine in `studies/design_basis/_verify_magnet_system/` (named), **(E)** engineering estimate with the reasoning given. UNVERIFIED marks what I could not check.

Method. I listed the claims the design depends on, recomputed each with code of my own (no import of the authors' study modules; a different formulation wherever one exists), re-opened the primary sources behind the quoted values, looked for missing terms, and reran seventeen of the authors' scripts on a temporary copy. Verdicts: confirmed, refuted (corrected value given) or uncertain (what would settle it).

Reproduce (each writes `results.json` next to itself; run as `.venv/Scripts/python.exe <script>`):

| short name | script | content | run time, threads |
|---|---|---|---|
| v01 | `v01_line_tilt/run.py` | spin line, tilt coefficient, requirement conversions, drift coefficients | 1 s |
| v02 | `v02_halbach_nominal/run.py` | XA, XC, LA rebuilt from the memo text; block lists; sensitivities; trims; stray field; single-layer limit; forces; demagnetising field | 30 s, 2 |
| v03 | `v03_permeability/run.py` | recoil permeability by a perturbation series on fine cell grids | 4 min, 2 |
| v04 | `v04_tolerance_shim/run.py` (600 builds per tier) | full-rebuild Monte Carlo, tray and coil shims, mount-C diamond, shim-cube tolerance (`fig_tolerance.png`) | 3.5 min, 2 |
| v05 | `v05_stray_shield_lock/run.py` | stray field of both imaging magnets, mu-metal can, steel can, separation distance, lock | 12 s |
| v07 | `v07_susceptibility/run.py` | field of the weakly magnetic resonator parts on the diamond | 1 s |
| v08 | `v08_thermal/run.py` | finite-volume heat models of the maser module and of the head | 10 s |
| v09 | `v09_system_checks/run.py` | pump optics, static field and pull forces of the plate, laser limits, gradient dB/dt, capacitor bank | 100 s, 2 |
| v10 | `v10_rerun/run.py` (quick group) and `--group heavy` | the authors' scripts rerun on a temporary copy and compared leaf by leaf; `results.json` merges both groups | 6 min local, 2; heavy group 28 min on the project Colab machine, 4 |

Shared module `vlib.py`: closed-form field of magnetised cuboids written from the surface-charge sums, bar-ring builder with exact per-bar errors, sample regions, spin-1 line, Biot-Savart loop, cell-centred finite-volume conduction solver. (There is no v06; its content went into v02 and v05.)

---

## 1 Conclusions

Summary. The two memos are numerically sound and their scripts reproduce exactly. Of 23 claims checked, 17 are confirmed (several with notes), 5 are refuted with corrected values (two of them in part) and 1 is uncertain. No refutation overturns a top-level decision (maser out of the head; magnet XA; passive tray plus eight coil channels; Sm2Co17; lock; heat stems; conducting coil former). One refutation changes a requirement that the whole system layout uses: the 1.5 mm steel can does not shield a microtesla-level disturbance by 30 but by 4 to 6 (7 at most), so "1.0 m inside the can" (MM-22, SYS-30) is not supported; the same criterion gives 1.5 to 1.8 m, and I recommend 2.0 m with the can as drawn, 3.0 m without, or a different can.

### 1.1 Verdicts

The fifteen claims the design depends on most are rows 1 to 6, 8, 10 to 13 and 16 to 19. Rows 7, 9, 14, 15 and 20 to 23 are supporting checks.

| # | memo | claim | verdict | corrected value or note |
|---|---|---|---|---|
| 1 | MM c1, c2, D9 | Line slope 28.025 kHz/uT; 10 uT rms = 280 kHz = 22.1 ppm = 17.3 mT/m over 2 mm; drift 2.3 uT = 64.5 kHz = 0.87 K of diamond; tilt +1.487 and +2.844 MHz/deg^2, so the line is a minimum at alignment | confirmed | 28.025; 280.25 kHz; 22.12 ppm; 17.32 mT/m; 64.46 kHz; 0.869 K; +1.48668 and +2.84430 MHz/deg^2 from the full Hamiltonian, +1.48668 and +2.84430 from my hand-derived second-order formula; the same in a second tilt plane (M, v01). "Minimise the line frequency" is right; the gain-medium memo's "maximise" is wrong |
| 2 | MM c3 | One layer of square bars around a 26 mm bore saturates: 0.21 T with 16 bars, 0.12 T with 24, 0.30 T with 12; 452 mT needs two layers or eight large bars | confirmed | 212.4, 119.2, 295.9 mT; 8 bars of 16 mm 549.6 mT; 10 bars 278 mT against the memo's 268 to 271 mT (M, v02, own packing routine) |
| 3 | MM c4, D2, D7, MM-07 to MM-12 | XA: 60 bars 7 x 7 x 36 mm, radii 18.162 / 29.658 mm, gap 0.479 mm: 452.11 mT, 0.89 uT rms over 2 mm, bore 26.9 mm, 69.2 mm outside, 72.5 mm long, 0.878 kg, zero dipole moment. XC and LA as stated. Block lists | confirmed, one note | Rebuilt from the text: 452.105 mT, 0.88 uT (0.82 uT over the mount-C slab), 26.88 / 69.18 / 72.48 mm, 0.8785 kg, moment 0; XC 452.10 mT, 1.64 uT; LA 154.855 mT, 0.95 uT; 30 mm variant 452.11 mT, 0.76 uT, 1.147 kg. The three block lists agree with the rebuilt geometry within 0.6 um and exactly in angle (M, v02). Note: 0.89 uT holds for rigid bars only (row 4) |
| 4 | MM c3, D10 | Recoil permeability lowers the field by 2.4 to 2.6 % (factor 0.9745) and raises the nominal spread of XA by 0.06 to 0.26 uT | field factor **confirmed**; spread **refuted** | Field: -2.46 % (mu_r 1.05) and -2.62 % (1.05 / 1.15) for XA, -2.45 / -2.63 % for XC, -2.38 / -2.55 % for LA. Spread of XA: 0.84 uT rigid becomes 1.9 uT (isotropic) and 3.0 uT (anisotropic) on an 8 x 8 x 24 cell grid; the memo's 0.90 and 1.10 uT are what its 2 x 2 x 3 cells give (I reproduce 0.91 and 1.14 with that grid). Re-tuning the gap alone does not recover it (on a 4 x 4 x 12 grid 1.64 and 2.46 uT become 1.60 and 2.33 uT at best) (M, v03) |
| 5 | MM c5 | As built, XA misses 10 uT: median 29 / 67 / 164 uT for the three tiers, yield 4 / 0 / 0 %; coils alone 42 / 3 / 0 % at 0.25 A and 99 / 54 / 2 % at 1 A | confirmed | Full rebuilds, 600 builds per tier: 29.4 / 69.9 / 156.6 uT, yield 3.7 / 0.2 / 0 %; coils 0.25 A 41 / 3 / 0 %; coils 1 A 99 / 51 / 3 %; B0 scatter 0.29 / 0.66 / 1.78 mT (M, v04). Tolerance tiers match Boergermann 2017 (L) |
| 6 | MM c5, D4, MM-14 to MM-16 | A 60-site tray of 1 mm cubes set from a noisy map, then coils: 2.0 to 2.1 uT median, yield 100 % at 10 uT and 99 % at 4.3 uT | confirmed, two conditions | Tray alone 2.9 to 3.1 uT (100 % at 10 uT, 91 to 96 % at 4.3 uT); tray plus coils 1.4 to 1.7 uT (100 %, 99.5 to 100 %); on the real mount-C diamond slab 1.5 to 1.9 uT (100 %, 97 to 99 %); 11 / 20 / 44 cubes median (M, v04). Conditions: (a) shim cubes with 10 to 20 % moment scatter need a third map pass or weighed cubes; (b) the two half-stacks must stay registered: 19 uT per mrad of mutual tilt and 64 uT per mm of lateral offset, not in the memo (M, v02, v04) |
| 7 | MM c7, D3, MM-06 | Sm2Co17 -158 uT/K against N42H -543 uT/K; RECOMA 30 HcJ at least 1,040, 30HE at least 1,500 kA/m; field along the magnetisation down to -689 kA/m in the bars (-548 at centres) | confirmed, one note | -158.2 and -542.5 uT/K (M, v01); catalogue values re-read: Br 1.09 / 1.12 T, HcJ 1,040 / 1,600 (grade 30) and 1,500 / 2,000 kA/m (30HE), -0.035 %/K between 20 and 150 C (L); -689.5 and -547.7 kA/m (M, v02). Note: the jig expands more than the bars; that adds -10 uT/K (aluminium) or -33 uT/K (PEEK) to the drift (M, v02; expansion of Sm2Co17 11 and 13 ppm/K (L), of the jig materials 23 and 47 ppm/K (E)) |
| 8 | MM c8, D5, MM-18, MM-19 | Trim coil 1.749 mT/A, 2.90 ohm, 0.95 W per mT; outer layer rotated 10 degrees gives -1.56 mT at 1.19 uT; twist 8 degrees -1.09 mT at 3.0 uT; gap +-0.1 mm gives -+1.68 mT and 3.8 to 5.3 uT | confirmed | 1.749 mT/A, 84.8 m, 2.90 ohm, 0.948 W (hand formulas); rotation -0.063 / -0.250 / -0.563 / -1.001 / -1.563 / -3.513 mT at 2 to 15 degrees with 0.90 to 1.48 uT and 0.349 degree of field direction per degree; twist -1.097 mT, 3.00 uT; gap -+1.676 mT, 5.28 and 3.82 uT; sensitivities -32.95, -11.64, -16.76 mT/mm (M, v02) |
| 9 | MM c9, D6 | Hall sensors cannot map the homogeneity: MLX90393 saturates at 50 mT; TMAG5170A2 reaches 300 mT with 2.6 % error | confirmed | Data sheet revision 012 of 18 Nov 2025: saturation onset 50 mT (option codes -011 to -014), 25 mT (-111) (L). TI page: +-75 / 150 / 300 mT, +-2.6 % at 25 C, drift +-2.8 % (L). 2.6 % of 154.86 mT is 4.0 mT, 4,000 times the 1 uT map accuracy |
| 10 | MM c10, D1; SYS c2 | Stray field at the old maser bay: 53.7 / 35.2 / 16.8 mT and 1,260 / 721 / 279 uT rms over the diamond (twin magnet); 26.2 / 18.7 / 9.9 mT and 480 / 322 / 146 uT (48-cube plate); 15 to 29 uT at 1 m | confirmed | Twin magnet 53.66 / 35.23 / 16.83 mT, 2.20 / 1.26 / 0.49 T/m, 1,255 / 718 / 278 uT, tilt 6.8 / 4.5 / 2.1 degrees; plate 26.20 / 18.67 / 9.86 mT, 473 / 317 / 144 uT; at 1 m 15.4 to 29.2 uT (146 A m^2) and 11.7 to 22.7 uT (113.5 A m^2) (M, v05). The decision to take the maser out of the head stands on either magnet |
| 11 | MM c10 (audit F5) | The present 1 mm mu-metal can shields by 1,149 at 1 mT but 12 at 20 mT and 1.5 at 58 mT | confirmed | No finite elements: exact linear shell with the permeability at the equator flux density, and a flux-capacity limit (the wall must carry 1.5 B R per unit length): 1,086 / 834 / 519 / 269 / 88 / 8.5 / 2.4 / 1.5 at 1 / 5 / 10 / 14 / 17 / 20 / 30 / 58 mT; saturation onset 18 mT (M, v05) |
| 12 | MM c10, MM-22, MM-23; SYS c3, D1, SYS-30 | A 1.5 mm low-carbon steel can of 70 mm radius shields by 30 (34 at 60 mm), so 1.0 m from the head is enough (model: 0.95 and 0.87 m) | **refuted** | The factor 30 is the permeability 2,550 to 2,770 that a B-H table starting at (100 A/m, 0.32 T) has when joined to the origin; I reproduce 29.7 with it. A 50 uT disturbance puts 3.5 to 3.9 mT and 6 to 9 A/m in the wall, a tenth of the coercive field (60 to 120 A/m (L)): the Rayleigh range, where annealed low-carbon iron has an initial permeability of 300 to 500 (L, the NETIC sheet the memo cites). Factor **4.1 to 6.2** (cylinder), 5.1 to 7.8 (sphere); 5.7 to 7.3 if the wall follows a Rayleigh initial curve at 50 uT amplitude. Same criterion: **1.6 to 1.8 m** (146 A m^2) or **1.5 to 1.7 m** (plate), not 0.95 or 0.87 m (M, v05) |
| 13 | MM c8, MM-20 | With the can at 1 m the lock holds 0.3 to 0.9 uT rms at 3 Hz unity gain | **refuted** (follows from row 12) | My loop reproduces the memo with a factor 34 (0.92 and 0.30 uT). With the real factor 4.1 to 6.2: 1.1 to 2.0 uT at 3 Hz; 0.54 to 0.66 uT needs 10 Hz and a discriminator at 0.1 uT/rtHz; a full reversal of the head (9 to 14 uT inside the can) reaches the capture range of +-11 uT (M, v05). "3 m without a can" is unaffected (2.94 and 2.70 m) |
| 14 | MM-13, SYS c16, D12 | The half-stacks of XA repel with 219 N (MM) or 209 N (SYS); a bar sees 28 N and 0.27 N m | bar loads confirmed; half-stack force **refuted** | **251 N**: 250.98 N from surface charge times field, 250.68 N from the gradient of the interaction energy, converged in quadrature. The memos' values come from `getFT` with coarse cells (2.3 x 2.3 x 4.5 mm in the magnet memo) next to a 0.48 mm gap. XC: 283.5 N (memo 285). Against the gap: 251 / 204 / 150 / 80 / 40 / 13 / 1.9 N at 0.479 / 1 / 2 / 5 / 10 / 20 / 40 mm; closing work 1.25 J. Bar: 28.7 N, 0.268 N m (M, v02) |
| 15 | MM c4, MM-24 | Stray field of the bare ring 1.3 mT at 0.1 m, 31 uT at 0.2 m, 0.29 uT at 0.5 m, 0.009 uT at 1 m | **refuted** (small) | The memo takes the largest of five directions; on 2,000 directions the largest values are 1.68 mT, 41 uT, **0.40 uT** and 0.012 uT (fall-off as r^-5). MM-24 (0.3 uT at 0.5 m) is not met by the bare ring (M, v02). No decision depends on it |
| 16 | SYS c9, D7, SYS-31 | Pump for a least rate of 1,000 /s in mount C: 1.41 W in the diamond, 1.26 W absorbed, 1.81 W of laser power; ratio 1.73 (9.86 from one end); unpolarised light needs 2.81 W; two heads give 1,660 /s and 2.10 W | confirmed | 1.407 W, 1.265 W, 1.809 W; 1.730 and 9.87; 2.81 W; 1,659 /s and 2.097 W; orientation factors 1.5 / 0.833 / 0.75 / 0 from the four <111> axes; absorption length 0.4817 mm; Fresnel loss of s-polarised light through the bond 12.9 % (M, v09). Laser head data re-read (L); its polarisation is still not stated on the page |
| 17 | SYS c10 to c12, D8, D9, SYS-34 to SYS-39 | Heat path: 11.93 K/W diamond to can, 322.4 K at 1.72 W, 410 K without stems, 314.0 K recommended, 0.52 K across the magnet in PEEK and 0.01 K in aluminium; pump-on: +22 K in 0.76 s (63 %), line +1.65 MHz | confirmed | Finite volumes: 11.97 K/W (12.02 on the coarse mesh), 322.44 K, 411.4 K, 314.15 K, 0.50 and 0.007 K; hand chain 11.5 K/W; +22.3 K, 0.75 s, 7.6 s to 90 %, +1.658 MHz (M, v08). "0.97 K/W can to room" is can to the air inside the cover, which is taken 2 K above the room |
| 18 | SYS c5, D3, D4, SYS-03 to SYS-05 | Face temperature at 1 W of coil power: 45.7 C on a plastic former, 41.7 C at 2 W/m/K, 40.8 C on alumina; allowed 0.47 / 0.78 / 0.93 W for 41 C; 41 C after 230 s on plastic | confirmed | 45.9 C (46.3 on the coarse mesh), 41.9 C, 40.9 C; idle 35.6 C; allowed 0.45 / 0.83 / 1.02 W by a direct solve (the memo adds the maxima of separate sources, which is the safe side); 41 C after 213 s (M, v08). 41 and 43 C are the values the memo read in IEC 60601-1 (not re-opened by me) |
| 19 | SYS c14, c16, D11 | Plate: 113.5 A m^2; 98 / 86 / 75 / 64 mT on the axis; 0.5 mT at 0.357 / 0.286 / 0.279 m; 254 mT at the skin; wall 4.9 and 2.6 mm for 400 mT; cube pull 105.2 N; 279 / 249 N to a steel table at 6 / 7 mm, 39 N at 30 mm; 170 N m at 1.5 T | confirmed | 113.45 A m^2; 98.08 / 86.43 / 74.84 / 64.06 mT; 0.357 / 0.286 / 0.279 m; 253.9 mT; 4.90 and 2.63 mm; cube pull 106.7 N at a 20 um gap (vendor 103.0 N, not re-opened: page refused); 279.1 / 248.6 / 39.3 N; 170.2 N m (M, v09, forces from surface charges and mirror images). ICNIRP 2009 limits re-read (L) |
| 20 | SYS c13, D10 | Class 1 limit 0.385 mW through 7 mm; optical density 3.59 per beam; eye hazard 208 to 333 m; skin limit exceeded 66 to 153 times | confirmed | 0.385 mW, 0.98 mW for 0.25 s, 3.591, 3.892 for two beams, 207.8 and 333.2 m, 66.1 and 152.8 (M, v09); the two limit expressions re-read in ICNIRP 2013 (L) |
| 21 | SYS c15, D4 | Gradient edges: 71 / 86 T/s against 208 T/s; any-edge limit 5.76 mT, reached at 17.9 A; 10 A is 56 % | confirmed (arithmetic) | 71.2 / 85.9 T/s; 208 T/s; 5.76 mT; 21.6 and 17.9 A; 46 and 56 % (M, v09); expression and the 80 % rule re-read in ICNIRP 2004 (L). The field per ampere (0.267 and 0.322 mT/A) is the memo's; I did not rebuild the gradient coils |
| 22 | SYS c7, D5 | A binary PIN-diode bank adds up to 142 mohm (Q 35 at 20 mm); 16 equal branches add at most 19 mohm (Q 68) | confirmed | Binary 0.1 / 26.8 / 69.5 / 144.8 mohm, Q 101 / 78 / 55 / 34; equal 0.1 / 12.9 / 19.1 / 19.9 mohm, Q 101 / 86 / 75 / 68; tank 234 / 250 / 394 / 297 V (M, v09; the split between fixed and switched capacitance is my assumption, which moves the 5 mm row only). Diode data re-read (L). The reverse-bias rule stays UNVERIFIED, as the memo says |
| 23 | MM c6, D8 | Yoked dipole: 2.93 kg with blocking rings for 452.1 mT in a 24 mm gap; as built 8.4 / 17 / 64 uT | **uncertain** | Not solved independently. A one-line magnetic circuit with the memo's leakage factor 1.53 gives 0.43 T before the blocking rings add flux (E), which is consistent. Settled by a second nonlinear solver or a 3D model; it is not the baseline |

Reproducibility: all 14 quick scripts of the two memos (MM s1, s2, s5, s6; SYS s1 to s10) rerun to exit code 0 and reproduce their committed `results.json` with a largest relative difference of 0 over 11,804 numeric values (M, v10, `results_quick.json`). The three heavy scripts (MM s3, s4, s7) were rerun on the project Colab machine and also reproduce exactly (1,929 values; `cloud/results_heavy.json`).

### 1.2 What I looked for and did not find

1. **A sign or factor slip in the line.** None. Levels at 452.10 mT are -9,800.1, 0 and +15,540.1 MHz: the pumped level is the upper of the pair (M, v01).
2. **A diamond that is larger than the 2 mm cube the magnet memo scores on.** The resonator memo's mount C is a tilted elliptical slab 2.50 x 3.06 x 1.0 mm (two stacked plates). Its rms half-extent is 0.65 / 0.63 / 0.50 mm against 0.577 mm for the cube. As built the spread over the slab is 1.09 to 1.11 times the cube value; after tray and coils it is 1.5 to 1.9 uT with 100 % yield at 10 uT (M, v04). The cube is a fair proxy.
3. **Magnetic parts of the resonator.** The tray is set from a map of the empty bore; rods, ring, can and diamond come later and are magnetised by 0.45 T. With a diamagnetic ceramic ring the added spread is 0.13 uT, dominated by the diamond against sapphire contrast (0.032 uT per ppm); a ring of +50 ppm gives 0.09 uT and one of +300 ppm 0.42 uT, 0.14 uT after a second-order shim (M, v07; susceptibilities from memory, UNVERIFIED). Not a risk unless a ferromagnetic part (nickel plating, a steel screw) gets inside the bore.
4. **Back-action of the can on the bore field.** The ring has no dipole and no quadrupole moment (its far field falls as r^-5, M, v02), so a concentric can returns only an r^2 term: about 0.75 x 1.3 mT x (1 mm / 70 mm)^2 = 0.2 uT at the edge of the diamond (E, image of an octupole in a high-permeability sphere). A can 3 mm off centre adds a gradient of about 1 uT across the diamond (E). The memo's open risk "steel can and end leakage" is therefore small; centre the can within 2 mm.
5. **A heat-path or optics error in the system memo.** None; every number I recomputed agrees within 1.5 %, most within 0.2 %.

---

## 2 Decisions recommended

V1. **Keep the top-level decisions.** Maser out of the head and out of the base unit (rows 10, 12); magnet XA with alternate XC and fallback LA (row 3); Sm2Co17 with HcJ of at least 1,500 kA/m (row 7); tray first, eight coil channels second, coils alone not an option (rows 5, 6); spin-line lock with a +-1 mT coil and layer rotation (row 8); no Hall array in the homogeneity loop (row 9); copper heat stems and a conducting jig (row 17); conducting coil former and the two hardware limits (rows 18, 21); two-ended polarised free-space pump (row 16); Class 1 enclosure (row 20); head without a switched bank first (row 22).

V2. **Replace MM-22, MM-23 and SYS-30 (row 12).** Choose one:
   - (a) distance: at least **2.0 m** between head and maser module with the 1.5 mm steel can as drawn (swing 1.2 to 1.8 uT for the twin's magnet with a factor 4.1 to 6.2, 0.9 to 1.4 uT for the plate), or at least 3.0 m without a can (unchanged);
   - (b) a can that really shields by 25 at 10 to 50 uT: 1 mm mu-metal at a radius of at least 100 mm, where the ring's own leakage is 0.26 mT mean and 1.3 mT at the worst spot of an end cap and the wall carries at most 0.05 T (M, v05); expected factor 50 to 250 for an incremental permeability of 10,000 to 50,000 (E), about 1.6 kg (E). This needs the three-dimensional model with a B-H curve that the magnet memo already lists as open;
   - (c) 1.0 m with the steel can only together with feed-forward from the stray-field monitor of MM D6 and a lock of at least 10 Hz with a discriminator at 0.1 uT/rtHz (0.5 to 0.7 uT rms, row 13).
   I recommend (a) for the first build because it needs nothing unproven. The 2.0 m tether of SYS D6 then defines a keep-out circle around the module that has to be marked.

V3. **Change the acceptance test of the can** in SYS 4.11.1 ("shielding factor with a test coil: at least 25"). A test coil that applies a few millitesla drives the wall to the steep part of the curve and will show about 25 (16 at 1 mT; E, section 4.5); the disturbance in use is 100 to 1,000 times smaller. Test at 10 to 50 uT and 0.1 to 3 Hz and expect 4 to 7 for steel.

V4. **Jig loads (row 14):** design the closing fixture, the jack screws and the gap stops for **251 N** (XA) and 284 N (XC), with a factor of safety on top; closing work 1.25 J.

V5. **Add a registration requirement for the two half-stacks (row 6).** As assembled: mutual tilt at most 0.3 mrad (0.02 mm across the 60 mm diameter, 6 uT) and lateral offset at most 0.05 mm (3.2 uT); both are removed by the tray. After shimming: stable to 0.05 mrad and 15 um (1 uT each). Guide pins and a metal-to-metal gap stop, not a jack screw under load, must hold the gap. This supports SYS D8 (aluminium jig) over a PEEK jig.

V6. **Quote the nominal spread with real bars (row 4):** 1.9 to 3.0 uT for XA instead of 0.89 uT; the shim removes it, so MM-02 is unchanged. In the code-change phase the twin needs more than the factor 0.9745 (MM D10): either a permeable-bar model with at least 6 x 6 cells per bar cross-section for the nominal map, or the statement that the rigid model understates the nominal spread by 1 to 2 uT.

V7. **Tray procedure (row 6):** three map-and-place passes instead of two, or cubes weighed and sorted to 10 % of moment. With 20 % cubes and two passes the yield at 10 uT falls to 93 to 99 % and at 4.3 uT to 30 to 55 %; a third pass restores 98 to 100 % and 70 to 81 %.

V8. **Drift coefficient (row 7):** use -169 uT/K (aluminium jig) or -192 uT/K (PEEK jig) for the magnet, not -158 uT/K. The lock is needed in any case, so nothing else changes.

---

## 3 Requirements derived

Corrections and additions to the requirements of the two memos.

| id | parameter | value | unit | basis |
|---|---|---|---|---|
| VMS-01 | distance of the maser module from the head (replaces MM-22, SYS-30) | at least 2.0 inside the 1.5 mm steel can; at least 3.0 without; 1.0 only with a measured small-signal shielding factor of at least 25 (20 for the 113.5 A m^2 plate) | m | M v05: swing 58.3 uT (twin magnet) or 45.4 uT (plate) at 1 m; steel factor 4.1 to 6.2 |
| VMS-02 | shielding factor of the module can, as specified and as tested (replaces the basis of MM-23) | stated for a 10 to 50 uT field at 0.1 to 3 Hz; 4 to 6 expected for 1.5 mm annealed low-carbon steel at 70 mm radius; 2.5 if not annealed (permeability 150, E) | - | M v05; L NETIC S3-6 sheet: initial permeability 300 to 500, coercivity 60 to 120 A/m |
| VMS-03 | mu-metal, if used around the module | inner radius at least 100 mm; ring leakage there 0.26 mT mean, 1.3 mT at the end caps | mm | M v05; E for the factor 50 to 250 |
| VMS-04 | centring of any can on the ring | within 2 | mm | E: octupole image, section 1.2 item 4 |
| VMS-05 | separating force between the half-stacks (replaces the 219 N of MM-13 and the 209 N of SYS 4.11.2) | 251 (XA), 284 (XC); 204 / 150 / 80 / 40 N at 1 / 2 / 5 / 10 mm (XA); closing work 1.25 J | N | M v02, two methods within 0.12 % |
| VMS-06 | registration of the half-stacks as assembled | tilt at most 0.3 mrad; lateral offset at most 0.05 mm | - | M v02: 19.1 uT/mrad (exact rigid rotation), 64 uT/mm |
| VMS-07 | registration of the half-stacks after shimming | stable to 0.05 mrad and 15 um | - | M v02: 1 uT each |
| VMS-08 | nominal spread of XA with permeable bars (note to MM-02) | 1.9 (mu_r 1.05) to 3.0 (1.05 / 1.15) | uT | M v03, 8 x 8 x 24 cells per bar |
| VMS-09 | shim cubes (adds to MM-14) | moment known within 10 % (weighed or measured), or three map passes | - | M v04 |
| VMS-10 | field map region (adds to MM-16) | cover the real diamond: +-1.55 mm along B0, +-1.3 mm in the other two directions for mount C | mm | E: a slab 2.50 x 3.06 x 1.0 mm tilted by 35.26 degrees spans 3.08 x 2.50 x 2.58 mm; the memo's +-1.2 mm map was enough in my runs (M v04) but ends 0.34 mm short along B0 |
| VMS-11 | magnet drift per kelvin (replaces -158 uT/K as the design value) | -169 (aluminium jig), -192 (PEEK jig) | uT/K | M v02: d ln B / d ln(jig scale) = -2.10; L expansion of Sm2Co17 11 and 13 ppm/K; E jig 23 and 47 ppm/K |
| VMS-12 | stray field of the bare ring at 0.5 m (replaces the basis of MM-24) | 0.40 (XA), 0.36 (XC) | uT | M v02, largest of 2,000 directions |
| VMS-13 | lock at 1.0 m behind a steel can, if option V2(c) is taken | unity gain at least 10 Hz, discriminator at most 0.1 uT/rtHz, feed-forward from the outside monitor | - | M v05: 0.54 to 0.66 uT rms |
| VMS-14 | allowed average coil power for a 41 C face (check of SYS-05) | 0.45 (plastic), 0.83 (2 W/m/K), 1.02 (alumina) by direct solve; keep the memo's 0.47 / 0.78 / 0.93 | W | M v08 |

---

## 4 Evidence

### 4.1 Validation of my solvers

| check | result | script |
|---|---|---|
| cuboid field (surface-charge sums) against magpylib, random boxes, inside and outside | 1.5e-15 relative | v02 |
| same on the extensions of edges and in face planes (where a naive logarithm is ln 0; `vlib.py` uses asinh differences) | 2e-15 | v02 |
| centre of a cube: B = 2 J / 3; centre of a long bar magnetised across: B = J / 2 | 0.666667; 0.50000001 | v02 |
| Biot-Savart loop from 240 segments against magpylib | 1.3e-10 | v02 |
| tilt coefficient, full Hamiltonian against hand-derived second-order formula | 1.4866763 against 1.4866763; 2.8443022 against 2.8443045 MHz/deg^2 | v01 |
| half-stack force, two methods (surface charge, energy gradient); two quadrature orders | 250.98 against 250.68 N; 250.984 against 250.977 N | v02 |
| half-stack errors, small-angle model against exact rigid rotation | offset identical (3.19, 12.47 uT); tilt 13.3 against 19.1 uT/mrad: the exact value is used | v02 |
| far field of both imaging magnets against their point dipoles at 5 m | 1.011 and 1.007 | v05 |
| shell formulas against the thin-wall limits | -0.2 % and -0.15 % | v05 |
| lock simulation against the closed form of an integrator loop | -1.6e-7 | v05 |
| my lock against the memo's cases (factor 34; unshielded) | 0.92 / 0.30 and 1.73 / 0.42 uT against 0.94 / 0.30 and 1.75 / 0.43; 3.05 / 2.23 against 3.1 / 2.2 | v05 |
| permeability series on one cube | first order 0.983333 against 1 - chi / 3, exact by symmetry: it checks sign and bookkeeping only; the discretisation is checked by the grid series of 4.3 | v03 |
| finite volumes: heated rod (peak, mean), hollow cylinder with convection, lumped cooling at one time constant | 3e-15, 3e-4, -8e-6, 7e-4 | v08 |
| finite volumes, mesh halved | maser module 322.52 to 322.44 K; head face 46.25 to 45.92 C | v08 |
| long cylinder magnetised across: inside B = J / 2; tilted disc far field | 0.5000003; 1.000000 | v07 |

### 4.2 The Halbach designs (v02)

Geometry rebuilt from the memo text only: bars at azimuth 2 pi i / n on the stated radius, body rotated by twice the azimuth, two half-stacks at +-(gap / 2 + length / 2), polarisation 1.105 T x 0.9745.

| | XA | XC | LA | 30 mm variant |
|---|---|---|---|---|
| field at the centre (mT) | 452.105 | 452.097 | 154.855 | 452.114 |
| rms spread, memo's region (uT) | 0.88 | 1.64 | 0.95 | 0.76 |
| rms spread, mount-C slab (uT) | 0.82 | 1.92 | - | 0.69 |
| rms spread, 3 mm cube (uT) | 3.2 | 7.2 | - | 2.5 |
| clear bore / outside diameter / length (mm) | 26.88 / 69.18 / 72.48 | 27.54 / 67.14 / 72.66 | 49.58 / 72.21 / 67.75 | 30.27 / 78.13 / 72.83 |
| mass (kg) | 0.8785 | 0.937 | 0.544 | 1.147 |
| smallest web between bars (mm) | 0.80 inner, 1.25 outer, 2.44 between layers | 2.74 | 1.99 | 0.80, 1.27, 2.54 |

The inner layer of XA sits exactly at the 0.8 mm web limit, so only the outer radius and the gap are free, as the memo says. Largest field along the magnetisation inside a bar: -689.5 kA/m (XA) and -674.7 kA/m (XC) on the memo's 9 x 9 x 5 grid; -547.7 and -494.6 kA/m at the centres. Stray field, largest of 2,000 directions: 1,683 / 41.5 / 0.400 / 0.0124 uT at 0.1 / 0.2 / 0.5 / 1 m (XA), exponent -5.00 between 0.5 and 1 m.

Coherent errors that an independent-per-bar Monte Carlo does not draw (M): top half tilted against the bottom half 6.4 uT at 0.33 mrad and 19.1 uT at 1 mrad (exact rigid rotation with magpylib objects; the pivot does not matter); top half offset along B0 3.2 uT at 0.05 mm and 12.5 uT at 0.2 mm; mutual twist of 0.2 degree nothing. Against 67 uT of random error these do not change the as-built numbers, and the tray removes them; they matter as stability requirements (V5). For comparison the memo's yoked magnet has 19.8 mT/m per mrad of pole tilt, which is 11.4 uT/mrad over the same cube: the Halbach is the more sensitive of the two to this error.

### 4.3 Recoil permeability (v03)

Perturbation series: induced polarisation mu0 chi H0 at the cell centres from the rigid-bar field, its field added at the diamond; second order on a coarser grid (+0.07 to +0.10 % of B0). First-order change of B0 is grid-independent within 0.02 %: -2.547 % (2 x 2 x 3 cells per bar) to -2.528 % (8 x 8 x 24). The spread is not:

| cells per bar | rigid | isotropic 1.05 | 1.05 along, 1.15 across |
|---|---|---|---|
| 2 x 2 x 3 (the memo's grid) | 0.84 uT | 0.91 uT | 1.14 uT |
| 2 x 2 x 12 | 0.84 | 1.07 | 1.44 |
| 4 x 4 x 12 | 0.84 | 1.64 | 2.46 |
| 6 x 6 x 24 | 0.84 | 1.84 | 2.87 |
| 8 x 8 x 24 | 0.84 | 1.91 | 3.03 |

The induced polarisation is concentrated near the bar faces and corners, which two cells across a bar cannot represent. Changing the gap by -40 to +80 um with permeable bars gives at best 1.60 uT (isotropic) and 2.33 uT (anisotropic) at +20 um, against 1.64 and 2.46 uT at the nominal gap (4 x 4 x 12 cells): the added term is not the z^2 term that the gap controls. Consequence: none for yield (the tray works on the measured map), but the design value "0.89 uT, 2.0 ppm" should not be quoted for real bars.

### 4.4 Tolerance and shimming (v04)

Every build is a full rebuild with six errors per bar (strength, two magnetisation angles, three positions), no linearisation; 600 builds per tier; cubes and coils added as vectors before the magnitude is taken. Tray: 60 sites at 12.2 mm radius, 1 mm cubes of 1.30 T along +-B0, at most 4 per site, solved from a 5 x 5 x 5 map over +-1.2 mm with 0.5 uT noise and 50 um position error (ridge start, rounding, integer coordinate descent, second pass on a new map). Coils: 16 radial loops of 9 mm and 2 axial loops, 20 turns, bounded least squares at 0.25 A on the true field without a power penalty (0.34 W median; the memo's line-width-based, power-penalised procedure uses 0.08 W and ends at 2.0 to 2.1 uT).

| XA, median rms spread in uT (yield at 10 uT / 4.3 uT) | T1 selected | T2 specified | T3 catalogue | memo |
|---|---|---|---|---|
| as built, 2 mm cube | 29.4 (3.7 % / 0.2 %) | 69.9 (0.2 % / 0) | 156.6 (0 / 0) | 28.8 / 67.2 / 164 |
| as built, mount-C slab | 30.2 | 74.0 | 164.9 | - |
| coils 0.25 A | 12.8 (41 % / 22 %) | 52.8 (3 % / 0.3 %) | 138.6 (0 / 0) | 12.1 / 49.5 / 147 |
| coils 1 A | 1.0 (99 % / 98 %) | 9.5 (51 % / 29 %) | 88 (3 % / 0.5 %) | 0.81 / 8.6 / 94 |
| tray, first pass | 3.0 (100 % / 93 %) | 3.1 (100 % / 90 %) | 3.7 (100 % / 72 %) | 3.6 / 4.0 (s6) |
| tray, second pass | 2.9 (100 % / 95 %) | 3.0 (100 % / 96 %) | 3.1 (100 % / 91 %) | 2.8 to 3.0 (s3); 3.2 (s6) |
| tray + coils, cube | 1.4 (100 % / 100 %) | 1.4 (100 % / 99.8 %) | 1.7 (100 % / 99.5 %) | 0.8 (s3); 2.0 to 2.1 (s6) |
| tray + coils set for the slab, scored on the slab | 1.5 (100 % / 98 %) | 1.6 (100 % / 99 %) | 1.9 (100 % / 97 %) | - |
| cubes, median / most | 11 / 30 | 20 / 52 | 44 / 113 | 26 / 54 and 48 / 95 (s6) |
| largest value after tray + coils | 4.2 | 4.5 | 5.2 | - |

One cube at the site on the B0 axis puts 114 uT and 33 mT/m on the centre, which is 19 uT rms over the diamond: the residual of 3 uT is the granularity of whole cubes, as the memo says.

Shim-cube tolerance (tray only, 300 builds, three passes; cube moments drawn per cube):

| cube moment scatter | T2 after pass 1 / 2 / 3: median uT (yield 10 uT / 4.3 uT) | T3 |
|---|---|---|
| 0 | 3.2 / 2.9 / 2.9 (100 / 95 % after 3) | 3.6 / 3.0 / 3.0 (100 / 96 %) |
| 10 % | 4.7 / 3.0 / 2.8 (100 / 98 %) | 6.2 / 3.4 / 2.9 (99.3 / 94 %) |
| 20 % | 7.2 / 4.1 / 3.2 (99.7 / 81 %) | 10.6 / 5.2 / 3.5 (97.7 / 70 %) |

The only 1 mm cube with a source verified by the system memo has edges of +-0.1 mm, which is about 10 % rms of moment if the edges vary independently (E).

### 4.5 Shields, distance and lock (v05)

Mu-metal can (row 11): see the table in section 1.1.

Steel can, 1.5 mm, inner radius 70 mm, exact linear shells:

| relative permeability | cylinder, transverse field | sphere | wall at 50 uT applied |
|---|---|---|---|
| 2,766 (end slope of the interpolated table; chord to the first point 2,546) | 29.7 | 38.9 | 4.5 mT, 1.3 A/m |
| 1,000 | 11.4 | 14.7 | 4.3 mT, 3.4 A/m |
| 500 (L, upper data-sheet value) | 6.2 | 7.8 | 3.9 mT, 6.2 A/m |
| 300 (L, lower data-sheet value) | 4.1 | 5.1 | 3.5 mT, 9.4 A/m |
| 150 (E, not annealed after forming) | 2.5 | 3.0 | 2.8 mT, 15 A/m |

Why the table value is the wrong one here: the XC06 sheet lists B at 100 A/m and above and a coercive field of at most 100 A/m (L). Joining the first point to the origin assigns the permeability of the knee (the largest the material has) to fields a hundred times weaker. Below the coercive field the response is the initial permeability; the NETIC S3-6 sheet, which the magnet memo itself quotes, gives 300 to 500 on annealed rings, with a maximum of 3,500 to 6,000 (L). The ring's own leakage biases the wall (1.3 mT in free space at 70 mm, 0.18 T in the wall as an upper bound); a small change on top of a bias sees the reversible permeability, which is not above the initial value (E). The memo's steel results at 17 to 58 mT applied (4 mm shells with 0.4 to 1.3 T in the wall) are inside the table and are not affected.

Amplitude dependence (E, illustration): with a permeability that starts at the data-sheet initial value and rises linearly in H to the table's first point (the Rayleigh form), the same can gives 4.5 to 6.4 at 10 uT applied, 5.7 to 7.3 at 50 uT, 8.4 to 9.6 at 200 uT, 16 at 1 mT and 25 at 5 mT (initial permeability 300 to 500; M, v05). The memo's value is therefore right for a millitesla test field and wrong by a factor 4 to 7 for the disturbance in use.

Distance for a 2.3 uT swing on reversing the head, d = (4e-7 m / (S x 2.3 uT))^(1/3):

| shielding factor S | twin magnet, 145.8 A m^2 | plate, 113.5 A m^2 |
|---|---|---|
| 1 | 2.94 m | 2.70 m |
| 4.1 | 1.84 m | 1.69 m |
| 6.2 | 1.60 m | 1.47 m |
| 11.4 | 1.31 m | 1.20 m |
| 30 (memo) | 0.95 m | 0.87 m |

Lock at 1 m, head waved at 1 Hz with the full on-axis field (29 uT before the can), lags of 3 / 1.85 / 0.4 ms, saturating discriminator; rms error in uT for a discriminator at 0.4 / 0.1 uT/rtHz:

| shielding factor | 3 Hz | 10 Hz | 30 Hz |
|---|---|---|---|
| 34 (memo's case) | 0.92 / 0.30 | 1.73 / 0.42 | 3.44 / 0.78 |
| 11.4 | 1.09 / 0.63 | 1.74 / 0.46 | 3.44 / 0.78 |
| 6.2 | 1.45 / 1.10 | 1.78 / 0.54 | 3.44 / 0.79 |
| 4.1 | 1.95 / 1.67 | 1.83 / 0.66 | 3.45 / 0.80 |
| 1 | 15 / 15 (peaks of 24 to 33 uT: not locked) | 3.05 / 2.23 | 3.62 / 1.06 |

Phase margin 84 / 72 / 44 degrees. The loop therefore still holds 2.3 uT at 1 m behind the real can, but with 50 to 85 % of the drift budget used instead of 13 to 40 %, and the static swing on a full reversal (9.4 to 14.2 uT) is at the +-11 uT capture range.

### 4.6 System memo: thermal, optical, static field (v08, v09)

Maser module, finite volumes against the memo's finite elements (K):

| case | diamond | can | across magnet | memo |
|---|---|---|---|---|
| S0 baseline, 1.72 W, 10 um bond, PEEK jig | 322.52 (322.44 fine mesh) | 301.86 | 0.47 (0.50 fine) | 322.4 / 301.9 / 0.52 |
| S3 bond 3 um | 319.26 | 301.86 | - | 319.1 |
| S5 no stems | 411.4 | 390.7 | 7.6 | 410.3 / 389.7 / 8.49 |
| S12 aluminium jig | 322.51 | 301.84 | 0.007 | 322.4 / - / 0.01 |
| S22 recommended, 1.26 W | 314.15 | 301.40 | 0.007 | 314.0 / 301.4 |
| S23 recommended, 2.10 W | 323.46 | 302.21 | - | 323.3 |
| S29 dry bond | 345.1 | 301.86 | - | 344.8 |

Hand chain per side (K/W): bond 5.56 (10 um) or 1.67 (3 um), thin rod section 8.50, free thick section 5.09, seat films 2.34, half of the seated length 1.45; two sides in parallel 11.5 (10 um) and 9.5 (3 um), against 11.93 and 10.03 in the memo and 11.97 in my solver.

Head on tissue (largest face temperature, C): idle 35.59 (memo 35.6); electronics 36.75 (36.7); coil 0.25 W 39.1 (39.0); coil 1 W on plastic 46.25, 45.92 with the mesh halved (45.7); 2 W/m/K 41.87 (41.7); alumina 40.93 (40.8); poorly perfused 50.1 (49.5). At 1 W on plastic 41 C is reached after 171 s on the coarse mesh and 213 s on the fine one (230 s), 43 C after 569 and 693 s (780 s).

Pump, static field, laser, gradients and bank: all values are in rows 16, 19, 20, 21 and 22 of section 1.1 and in `v09_system_checks/results.json`. Two details: (i) with handbook indices 1.773 and 2.426 the refraction angle is 24.96 degrees instead of 25.07; the path changes by 0.1 %. (ii) The largest field 0.2 mm outside a bare pole face is 1.02 T on my finer grid against 0.98 T; the wall for 400 mT is unchanged (4.90 mm).

### 4.7 Reruns of the authors' scripts (v10)

Quick group, local, on a temporary copy with the same folder layout (M, `v10_rerun/results_quick.json`):

| script | exit | seconds | numeric values compared | largest relative difference |
|---|---|---|---|---|
| maser_magnet s1, s2, s5, s6 | 0 | 2.5, 51, 8, 5 | 122, 411, 307, 204 | 0 |
| system s1, s2, s3, s4, s5 | 0 | 5, 3, 54, 2, 22 | 52, 542, 5,396, 194, 3,211 | 0 |
| system s6, s7, s8, s9, s10 | 0 | 30, 3, 17, 4, 3 | 588, 78, 143, 162, 394 | 0 |

Heavy group on the project Colab machine (Linux, NumPy 2.4.6, SciPy 1.18.1, four threads; M, `v10_rerun/cloud/results_heavy.json`; job 1229-070739-82a394, 1,707 s):

| script | exit | seconds | numeric values compared | largest relative difference |
|---|---|---|---|---|
| maser_magnet s7 (coexistence) | 0 | 444 | 683 | 0 |
| maser_magnet s3 (tolerance Monte Carlo, 1,000 builds per tier) | 0 | 721 | 819 | 0 |
| maser_magnet s4 (yoked dipole) | 0 | 541 | 427 | 0 |

All seventeen scripts therefore reproduce their committed results exactly (13,733 values). Exact agreement of the heavy group is expected only on the machine the authors used; on another NumPy build the last digits may differ.

### 4.8 Literature re-opened

| source | what the memos quote | what I read |
|---|---|---|
| Day et al., arXiv:2405.07486v2 | Spinflex magnet; 38 mm for about 242 mT, 23 mm for about 450 mT; about 10 uT over a 5 mm sphere at 40 to 50 mm; coil range about 50 mT up to 1 A; Hall probe 18 mm from the sample; 119(1) uT; 41(2), 39(1), 52(2) uT; Lasertack LAB-520-1500, 2.6 mm beam, 1.61 W; T1 6.65(10) and 2.57(12) ms; ceramic 2.56, helium 0.15, air 0.026 W/m/K; sample 1.8 x 1.9 x 2.0 mm, 6.84 mm^3 | all as quoted (L) |
| Arnold RECOMA catalogue | grade 28: Br 1.04 / 1.10 T, HcJ 1,200 / 2,000 kA/m; grade 30: 1.09 / 1.12 T, 1,040 / 1,600 kA/m; 30HE: 1.09 / 1.12 T, at least 1,500 kA/m; -0.035 %/K; 8.3 g/cm3; 10 W/m/K; 350 J/kg/K; flexural strength 120 MPa | all as quoted (L); also expansion 11 (along) and 13 (across) ppm/K. The magnet memo's 370 J/kg/K (marked unverified there) should be 350 |
| Boergermann, IPAC2017 TUPAB041 | specification about 1 % and +-1 degree; within one undulator below +-0.5 %; all blocks within +-0.5 degree, rms below 0.2 degree; north-south effect +-3 to 4 % | as quoted (L); the paper also says +-0.7 % or better is usual |
| Bluemler and Soltner, arXiv:2305.17227 | hard to build much below 100 ppm without shimming; mu_r 1.05 (NdFeB) and 1.03 to 1.11 (SmCo); sorting gains about an order of magnitude | as quoted (L) |
| Magnetic Shield Corp., NETIC S3-6 | saturation 2.15 T, initial permeability 300 to 500, maximum 3,500 to 6,000 | as quoted (L); also coercivity 60 to 120 A/m, measured on final annealed rings |
| Industeel XC06 sheet 01/2026 | B = 0.32 / 1.29 / 1.49 / 1.61 / 1.73 / 1.85 / 2.00 / 2.17 / 2.25 T at 1 to 1,000 A/cm | as quoted (L); also coercive field at most 100 A/m and relative permeability about 1,180 at 1,000 A/m; no value below 100 A/m is given |
| Melexis MLX90393, revision 012 | saturation onset 50 mT (25 mT for the thin-concentrator option); offset drift below +-1,000 LSB | as quoted (L) |
| TI TMAG5170 page | +-75 / 150 / 300 mT (A2); +-2.6 % at 25 C; drift +-2.8 % | as quoted (L) |
| Acosta et al., arXiv:0911.3938 | dD/dT = -74.2(7) kHz/K, 280 to 330 K | as quoted (L, abstract) |
| Lasertack LAB-520-1500 page | 1.5 W, 518 to 532 nm, 3.8 x 3.8 mm, 0.2 x below 1.3 mrad, 18 W of heat, 200 g, 799 EUR without VAT, threshold 150 to 500 mA | as quoted (L); polarisation and number of emitters not stated |
| MACOM MA4P7470F-1072T page | 800 V, 0.80 ohm, 0.70 pF, 6.5 us, 12 W, 13 K/W, non-magnetic | as quoted (L) |
| ICNIRP 2013 (laser), 2004 (MR), 2009 (static) | 18 t^0.75 J/m2 and 10 W/m2 (0.39 mW); dB/dt = 20 (1 + 0.36 / tau) T/s and 80 % in normal mode; 400 mT public, 2 T and 8 T occupational | as quoted (L) |

Not re-opened: IEC 60601-1 excerpt, 21 CFR 1040.10, Tayler and Sakellariou 2017, the Electron Energy sheet, the Vacuumschmelze brochure, the Metrolab sheet, the K&J cube page (refused), the remaining vendor pages of SYS 4.11.3. Numbers that rest on them are UNVERIFIED by me.

---

## 5 What would change these conclusions

1. **A measured small-signal shielding factor of the steel can.** If a formed and hydrogen-annealed can of high-purity iron shows 20 or more at 10 to 50 uT, MM-22 stands as written. Nothing I read supports that for sheet steel; the measurement costs one coil and one fluxgate.
2. **A lock discriminator at 0.1 uT/rtHz or better with 10 Hz of bandwidth, proven on the line.** Then 1.0 m behind the steel can is workable (0.5 to 0.7 uT rms) and V2(c) becomes the cheap option.
3. **A larger imaging magnet.** All distances scale with the cube root of its moment.
4. **Bars with internal inhomogeneity beyond the dipole-type errors drawn here.** A north-south effect of +-3 % equals a shift of the magnetic centre by about 0.035 mm along the easy axis (E: linear profile, a / 6 x 0.03), which adds to the 0.05 mm position error of tier T2 in quadrature (as-built median about 77 instead of 70 uT, from the memo's class medians 24 / 39 / 51 uT). The tray has margin for that; a strongly non-dipolar lot would need the subdivided Monte Carlo the magnet memo proposes.
5. **A permeability of the Sm2Co17 lot far from 1.05 / 1.15.** The nominal spread scales with the susceptibility (row 4); the shim result does not depend on it.
6. **A jig that creeps.** With 251 N on the joint and 19 uT/mrad, a PEEK structure between the half-stacks would undo the shim; this is the main reason to prefer the slotted aluminium jig of SYS D8.
7. **Different tissue or contact conditions for the head.** My face temperatures reproduce the memo's model, not a measurement; the memo's step V11 remains the real test.

---

## 6 Open risks and how to retire them in simulation

| risk | why it matters | simulation that retires it |
|---|---|---|
| Small-signal shielding of the module can (steel, or steel plus mu-metal) around a ring that leaks 1 to 10 mT onto it | sets the room layout (1 m, 2 m or 3 m) | 3D magnetostatics with a hysteresis-aware material: initial curve to the bias point set by the ring, then a linear step with the reversible permeability; output the factor for a 10 uT transverse field. A Rayleigh model (mu = mu_i + nu H) is enough |
| Hysteresis of the can inside the return path of the lock coil | the coil's 1.1 A m^2 at full trim puts about 0.3 mT on a wall at 70 mm (E), 30 A/m in the steel: actuator gain depends on amplitude and history | same model with the lock coil as source; output gain against amplitude and the remanent field after a 1 mT excursion |
| Registration of the half-stacks under 251 N, through temperature cycles | 19 uT/mrad and 64 uT/mm undo the shim | linear-elastic and creep model of the joint with the force table of v02; output tilt and offset after a 10 K cycle |
| Nominal spread with permeable bars (1.9 to 3.0 uT) | uses the allocation of MM-02 before any tolerance | re-tune XA with a permeable-bar model (gap, outer radius and the sin 2 phi modulation the memo uses for XB); my series in v03 is fast enough for an optimiser |
| Tray and coils share the shell between 11.7 and 12.7 mm radius with the can at 10 mm and the bar corners at 13.44 mm | a different cube radius changes the authority (field of a cube falls as r^-3) | repeat v04 with the as-drawn tray; one parameter |
| Shim cubes of the only verified source are N45 and +-0.1 mm | 10 % moment scatter (row 6) and coercivity below MM-14 | already covered by the three-pass result; the coercivity needs the material curve at 60 C |
| Yoked alternative (row 23) | second choice if the Halbach cannot be shimmed | second solver or 3D model; only if the alternative is taken up |
| Polarisation of the 520 nm head | halves the pump rate if unpolarised (row 16) | none; a measurement (SYS step M4) |

---

## 7 References

Opened for this report (numbers tagged (L) come from these):

1. T. Day et al., "A room-temperature solid-state maser amplifier", arXiv:2405.07486v2, HTML full text. https://arxiv.org/html/2405.07486v2
2. Arnold Magnetic Technologies, RECOMA sintered SmCo catalogue (grade sheets 28, 28HE, 30, 30HE, 30S). https://www.arnoldmagnetics.com/wp-content/uploads/2017/10/Recoma-Combined-160301.pdf
3. F.-J. Boergermann, "Improvements in production of permanent magnets and pole-pieces for undulators", Proc. IPAC2017, TUPAB041. https://proceedings.jacow.org/ipac2017/papers/tupab041.pdf
4. P. Bluemler and H. Soltner, "Practical concepts for design, construction and application of Halbach magnets in magnetic resonance", arXiv:2305.17227. https://arxiv.org/pdf/2305.17227
5. Magnetic Shield Corporation, NETIC S3-6 stress annealed sheet data. https://www.magnetic-shield.com/content/Netic%20Stress%20Annealed%20Sheet%20Data%20.pdf
6. Industeel (ArcelorMittal), XC06 data sheet, 01/2026. https://industeel.arcelormittal.com/fichier/ds-offshore-xc06
7. Melexis, MLX90393 data sheet, revision 012, 18 Nov 2025. https://media.melexis.com/-/media/files/documents/datasheets/MLX90393-datasheet-melexis.pdf
8. Texas Instruments, TMAG5170 product page, read 2026-12-29. https://www.ti.com/product/TMAG5170
9. V. M. Acosta et al., "Temperature dependence of the nitrogen-vacancy magnetic resonance in diamond", arXiv:0911.3938 (abstract). https://arxiv.org/abs/0911.3938
10. Lasertack, 1.5 W 520 nm lab laser PD-01395. https://lasertack.com/us/store/1-5w-520nm-lab-laser-pd-01395/
11. MACOM, MA4P7470F-1072T. https://www.macom.com/products/product-detail/MA4P7470F-1072T
12. ICNIRP, laser guidelines, Health Phys. 105(3):271-295 (2013). https://www.icnirp.org/cms/upload/publications/ICNIRPLaser180gdl_2013.pdf
13. ICNIRP, "Medical magnetic resonance (MR) procedures: protection of patients", Health Phys. 87(2):197-216 (2004). https://www.icnirp.org/cms/upload/publications/ICNIRPMR2004.pdf
14. ICNIRP, static magnetic field guidelines, Health Phys. 96(4):504-514 (2009). https://www.icnirp.org/cms/upload/publications/ICNIRPstatgdl.pdf
15. S. Sgobba, "Physics and measurements of magnetic materials", arXiv:1103.1069 (text on iron grades: initial and maximum permeability fall with cold work and are restored by annealing; its table of values could not be extracted). https://arxiv.org/abs/1103.1069

Read in the repositories: the two memos under review and their study folders; `resonator.md` (mount C: two ellipses 2.50 x 3.06 x 0.5 mm, tilted by 35.26 degrees), `gain_medium.md` (GM-02 to GM-06), the twin's `nv_maser.physics.halbach_3d` (imaging magnet builder, used as the specification of the stray-field source).

Quoted from memory and not opened: volume susceptibilities of diamond, sapphire, fused silica and copper (after J. F. Schenck, Med. Phys. 23, 815 (1996)); they enter only section 1.2 item 3.
