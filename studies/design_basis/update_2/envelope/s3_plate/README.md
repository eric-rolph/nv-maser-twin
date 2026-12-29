# Update 2, envelope, simulation 3: the plate as built and the gradient at the shallow station

The plate study S01 found that no plate of stock cubes holds the +-5 % gradient tolerance of
REQ-PLT-007 at the 5 mm station. This simulation asks whether that tolerance can be replaced by a
calibration rule: does a scan that takes its station frequency and its gradient from a measured
map keep the depth of the slice and its thickness within their limits, whatever the plate?
Everything here is a model; nothing has been built or measured.

```text
python studies/design_basis/update_2/envelope/s3_plate/run.py            13 min, one thread
python studies/design_basis/update_2/envelope/s3_plate/run.py --quick    30 plates of one class, 25 s
python studies/design_basis/update_2/envelope/s3_plate/run.py --check    full run compared with results.json
```

## Model and its checks

The as-built plates are those of S01: its sampler (`sample_plate`, same seed, so plate i here is
plate i there) and its magnetostatic solver with permeable cubes, both imported from
`studies/validation/S01_plate_as_built/`. 300 plates per cube class. For every plate the field on
the axis is taken at seven stage positions 0.5 mm apart about each station and "measured" by a
simulated Hall probe: stage datum against the cover plane +-0.05 mm, stage repeatability
+-0.01 mm, probe gain +-0.2 %, probe noise +-10 uT (uniform; estimates of the class of a bench
stage and a calibrated probe, no data sheet opened: UNVERIFIED, bracketed below). A parabola
through the seven readings gives the field and the gradient of the station.

Four ways of setting a station are compared:

- the table of the basis;
- the table times one scale factor fitted to the four stations;
- the measured Hall map;
- the Hall map tied to the NMR frequency of a thin reference layer at a known depth (+-0.05 mm):
  the head's own resonance fixes the absolute value of the map, so the probe gain drops out and
  the position of the layer is what remains.

| check | error | tolerance |
|---|---|---|
| nominal plate on the grid of the Monte Carlo against the converged table of S01, B0 at the four stations | 0.013 % | 0.2 % |
| nominal plate with real material against the table of the basis (S01 finds -0.19 to -0.28 %) | 0.29 % | 0.5 % |
| 95th percentile of the gradient deviation at 5 mm from 300 plates against the 2000 plates of S01: as bought, sorted, sorted and placed | 0.4 %, 4.3 %, 2.8 % | 15 % |
| map with a gain error only: depth error at 5 mm against the closed form 0.95 x gain x B0 / G | 7.5 % | 12 % |

## Results (95th percentile over 300 plates, at 5 / 10 / 15 / 20 mm)

| | cubes as bought | sorted | sorted, the 16 best at the centre |
|---|---|---|---|
| gradient against the table (%) | 17.2 / 7.8 / 4.9 / 3.7 | 9.8 / 4.8 / 3.6 / 3.1 | 7.0 / 3.8 / 3.0 / 2.8 |
| depth of the slice against its label, Hall map alone (mm) | 0.15 / 0.13 / 0.12 / 0.12 | 0.15 / 0.13 / 0.12 / 0.12 | 0.15 / 0.13 / 0.12 / 0.12 |
| the same, map tied to the NMR reference layer (mm) | 0.048 | 0.048 | 0.048 |
| stated slice thickness against the true one, gradient of the map (%) | 0.8 / 0.6 / 0.6 / 0.6 | 0.8 / 0.6 / 0.6 / 0.6 | 0.7 / 0.6 / 0.6 / 0.6 |

With the table alone the depth label of a sorted plate is off by up to 2 mm (the plate is weaker
or stronger than the table by up to 3 %), and with one scale factor by up to 0.3 mm at 5 mm; the
numbers per class are in `results.json`. Limits: 0.1 mm for the depth (the only depth tolerance
of the basis, T-V12) and 5 % for the stated slice thickness (the intent of REQ-PLT-007).

The map accuracy, for sorted cubes (depth in mm with the Hall map alone; slice in %):

| one input changed | depth at 5 / 10 / 15 / 20 mm | slice |
|---|---|---|
| probe gain 0.1 % | 0.090 / 0.083 / 0.079 / 0.075 | 0.8 / 0.6 / 0.6 / 0.6 |
| probe gain 0.5 % | 0.30 / 0.25 / 0.22 / 0.20 | 0.9 / 0.8 / 0.8 / 0.7 |
| stage datum 0.02 mm | 0.14 / 0.12 / 0.10 / 0.10 | 0.7 / 0.7 / 0.6 / 0.7 |
| stage datum 0.10 mm | 0.19 / 0.17 / 0.16 / 0.15 | 0.8 / 0.6 / 0.6 / 0.6 |
| probe noise 50 uT | 0.14 / 0.12 / 0.11 / 0.11 | 1.9 / 2.1 / 1.6 / 2.0 |
| stage repeatability 0.03 mm | 0.14 / 0.11 / 0.11 / 0.11 | 1.3 / 1.5 / 1.3 / 1.3 |

A gain error e moves the depth label by e B0 / G: 0.13 / 0.11 / 0.09 / 0.09 mm for 0.2 %.

## What this means for the design

1. **The gradient tolerance at 5 mm becomes a calibration rule.** With the map, the stated
   slice thickness is right to 0.8 % (2.1 % with a noisy probe) for every cube class, although the
   gradient itself is off by up to 9.8 % with sorted cubes. Keep +-5 % for 10 to 20 mm (sorted
   cubes: 4.8 / 3.6 / 3.1 %), and state +-10 % at 5 mm as a check against gross faults.
2. **A Hall map alone does not hold the depth within 0.1 mm** (0.15 mm at 5 mm with a 0.2 %
   probe): the map must be tied to the NMR frequency of a thin reference layer at a known depth.
   Then the depth is as good as the position of that layer (0.05 mm).
3. **Keep sorting and add the placement rule** (the 16 cubes with the smallest measured
   deviations nearest to the axis, direction measured to +-0.2 degree): it does not change what
   the scan knows, but it brings the slice thickness at 5 mm from within 9.8 % of its design
   value to within 7.0 %, and the signal per slice with it.
4. What a slice at 5 mm contains still varies from plate to plate by up to 10 %: thickness and
   signal are those of the plate that was built, known but not chosen.

A builder must measure first: the accuracy of the stage and of the probe that are used (the
values above are estimates), and the position of the reference layer.
