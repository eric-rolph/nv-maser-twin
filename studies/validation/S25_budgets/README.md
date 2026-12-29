# S25 Partition budgets

Validation item S25 of the design basis (section 11.1): mass, power, volume and tether budget of
head, base unit and maser module, recomputed from the dimensions of the basis with densities and
data-sheet values. Requirements REQ-SYS-001, -002, -003, -005, -006, -008, risk R5.

This is a budget. Nothing has been built or weighed.

```text
python studies/validation/S25_budgets/run.py     about 3 s (--quick does the same)
```

Files: `run.py`, `results.json`, `waivers.json`, `fig_budgets.png`.

## What was computed

Every item has a low, a nominal and a high value: the lightest and heaviest build the basis
allows, not a statistical range. Volumes come from the dimensions in `design_basis.yaml` (cube
count and edge, pitch, walls, cover, coil, foil) and from the outline dimensions the basis prints
only in its text (housing 126 x 118 x 38 mm, former 44 x 5 mm; recorded as inputs). Densities are
handbook values; the cube density is the vendor's 7.50 g/cm3 (low, nominal) and the data sheet's
7.6 g/cm3 (high). Two data sheets were opened: RG400/U coaxial cable (0.195 in, 0.042 lbs/ft,
1,900 Vrms) and the console board (5 V, 2 A at most, 106.8 x 60.0 x 21.1 mm). The masses and
powers of the base unit and of the maser module are the engineering estimates of the system memo;
only their sums, the peak power and the air flow are recomputed. Gradient resistances,
inductances and track length, and the comparison values of the checks, are read from the results
files of the second verification of the basis (`studies/design_basis/_verify_basis_safety/`).

Left out: prices; the masses of parts that have no drawing (grip, bosses, connectors) other than
as an allowance; the supply current of the RF amplifier, whose data sheet could not be opened.

## Checks of the arithmetic

| check | error | tolerance |
|---|---|---|
| mass of one cube from volume and vendor density against the vendor's 15.37 g | 5e-4 | 0.5 % |
| resistance of AWG 18 wire against the wire table | 3e-3 | 0.5 % |
| RG400 built up from its layers against its data sheet (the same function builds braid and jacket of the tether) | 6e-4 | 3 % |
| the item list of the basis as typed here against the total recorded for it by the second verification | 2e-5 | 0.1 % |
| air flow for 5 K at 74 W against the value of the basis (the function that gives the REQ-SYS-008 result) | 1.8 % | 3 % |
| tether mass per metre against the second verification's build-up (0.357 against 0.375 kg/m) | 4.7 % | 7 % |
| resistance of a 2 m gradient pair against the wire table | 3e-3 | 1 % |
| voltage for the 30 us edge through the tether pair, Gx and Gy, against the second verification | 7e-5, 5e-5 | 1 % |
| head mass, nominal, against the second verification (1.481 against 1.557 kg) | 4.9 % | 7 % |
| magnet, coil, foil with gradient board against the second verification | 5e-4, 1e-16, 4e-6 | 1 % |
| average power of the Gx winding against the second verification | 7e-3 | 1 % |
| RF amplifier: output over input at the peak gives back the efficiency | 0 | 1e-9 |

The two 7 % bands are wide because they compare two estimates built from assumed walls, lids and
insulation; they catch a slipped dimension, not a difference of opinion. Of seven deliberate
errors tried on the study, five fail a check; a swap of the two wall thicknesses does not (no
independent value exists for the housing), and a typed rail voltage cannot, which is why the
rail is now read from the basis.

## Head mass (REQ-SYS-002)

| item, g | list of the basis | low | nominal | high |
|---|---|---|---|---|
| magnet, 64 cubes | 983.7 | 983.2 | 983.2 | 996.3 |
| tray and lid | 85.3 | 42.1 | 55.3 | 68.8 |
| joint film and adhesive | 8.0 | 2.5 | 2.5 | 8.0 |
| coil | 3.0 | 3.0 | 3.0 | 3.0 |
| former, cast | 15.0 | 14.5 | 16.7 | 19.6 |
| screen and cover insert | 6.0 | 2.1 | 2.1 | 6.0 |
| RF foil and gradient board | 27.0 | 14.5 | 21.0 | 21.0 |
| front-end board with can | 35.0 | 30.8 | 30.8 | 37.8 |
| housing | 177.6 | 110.6 | 153.1 | 179.7 |
| fasteners | 25.0 | 12.0 | 20.0 | 25.0 |
| strain relief, wiring, sensors, reference coil | 50.0 | 40.0 | 50.0 | 60.0 |
| tether on the hand, 0.4 m | 119.7 | 112.9 | 142.9 | 167.5 |
| **total, kg** | **1.535** | **1.368** | **1.481** | **1.593** |

The recomputed nominal is 54 g below the list of the basis: the tray is lighter (a lid thicker
than 0.3 mm has no room in the stack in front of the magnet), the housing shell is lighter, the
tether is heavier. Limit 1.60 kg: met at the nominal value and, by 7 g, at the heaviest build.

**Three recomputations of the same list do not agree**, and no drawing decides between them:

| | lightest | nominal | heaviest |
|---|---|---|---|
| list of the basis | | 1.535 | |
| this study | 1.368 | 1.481 | 1.593 |
| second verification (safety report, its own volumes and densities) | 1.452 | 1.557 | 1.661 |

The second verification takes a closed 2 mm tray (83 g against 55 g here) and a heavier housing
(187 g against 153 g); its nominal already counts one capacitor card.

Missing from the list of the basis:

| item | low | nominal | high |
|---|---|---|---|
| capacitor card with contacts (one is always plugged in) | 8 | 10 | 17 |
| solid front between cover and foil over the whole face (what the panel's thermal models assumed) | 0 | 69 | 69 |
| connector pair if the tether unplugs at the head | 0 | 0 | 60 |
| strap or contact frame against motion (risk R4) | 0 | 20 | 40 |
| ground-contact electrode and its lead (interface IF-01) | 3 | 5 | 10 |

With these the head is 1.379 / **1.585** / 1.789 kg: 15 g inside the limit at the nominal value.

**The housing front decides both the face temperature (S09) and the mass.** The volume between
cover and foil outside the former is 57.8 cm3 over the whole face and 35.9 cm3 over the outline
of foil and gradient board. Head with the left-out items, by front (the cast compound of the
former at 2.0 / 2.3 / 2.7 g/cm3, the same densities as for the former itself):

| front between cover and foil | front, g | head, kg (this study's items) | head, kg (second verification's items) |
|---|---|---|---|
| hollow (air) | 0 | 1.516 | 1.582 |
| plastic over the board outline only | 43 | 1.559 | 1.625 |
| plastic over the whole face | 69 | 1.585 | **1.652** |
| former compound over the board outline only | 72 / 82 / 97 | 1.598 (1.451 to 1.817) | **1.665** |
| former compound over the whole face | 116 / 133 / 156 | **1.649** (1.495 to 1.876) | **1.715** |

Bold values exceed the 1.60 kg limit. The front that S09 examines as the fix for the face
temperature, the former compound over the whole face, does not fit the limit with either item
list. Over the board outline only it fits by 2 g with this study's items and not with the second
verification's. The verdict on REQ-SYS-002 is therefore: met for the items the basis lists, at
this study's nominal; **not met** once the head carries the front its thermal claim needs, or
with the second verification's item masses and the left-out items. The ranges straddle the limit
in every case, so the first build must be weighed.

The magnet alone is 983.2 g at the vendor density and 996.3 g at the data-sheet density, against
its own limit of 1.000 kg (REQ-PLT-001): 4 to 17 g of margin.

**Cassettes in the same frame.** Removing one row of cubes saves 122.9 g and needs a spacer of 7
to 25 g:

| cassette | basis prints | with the item masses of the basis, same frame | recomputed items, same frame |
|---|---|---|---|
| 8 along | 1.54 | 1.535 | 1.37 / 1.48 / 1.59 |
| 7 along | 1.39 | 1.420 / 1.428 / 1.437 | 1.25 / 1.37 / 1.49 |
| 6 along | 1.24 | 1.304 / 1.321 / 1.339 | 1.14 / 1.27 / 1.40 |

The 1.39 and 1.24 kg of the basis shrink the housing and the tray with the cassette; a cassette
that "drops into the same frame" does not do that. Against the one-hand guideline of 1.40 kg the
7-along cassette is above it with the item masses of the basis (1.43 kg, as the second
verification found) and below it with the recomputed items (1.37 kg), until the missing items
are added (1.48 kg). **What the 7-along cassette changes: 107 g, not 150 g**, and whether it
meets 1.40 kg depends on the tray, the housing and the front fill, none of which is drawn.

## Head power (REQ-SYS-003)

Coil and tank 1.00 W (the hardware limit), diode bias and switch loss 0.35 W, preamplifier and
line driver 0.30 W, sensors 0.05 W, gradient board 0.11 W (one 300 us pulse of 8 A per axis and
repetition with its two 30 us edges: 0.22 A r.m.s. in 0.98 and 1.38 ohm): **1.81 W**. As a sum
this is inside the 2.5 W of the requirement and 0.01 W above the 1.8 W budget. Whether the face
stays at 41 C is the question of S09, which finds that it does not at 2.5 W, and at 1.8 W only
with help that the basis does not ask for.

## Tether (REQ-SYS-005)

| item, kg/m | low | nominal | high |
|---|---|---|---|
| 3 x RG400 | 0.188 | 0.188 | 0.206 |
| 2 x twisted pair AWG 18 | 0.035 | 0.039 | 0.042 |
| small cores AWG 26 (ten signal, three supply) | 0.018 | 0.024 | 0.024 |
| overall braid | 0 | 0.056 | 0.087 |
| jacket | 0.041 | 0.051 | 0.060 |
| **total** | **0.282** | **0.357** | **0.419** |

The limit of 0.30 kg/m is **not met** at the nominal value: the three coaxial lines alone are
0.19 kg/m and the system memo left 60 g/m for everything else. Without the overall braid the
tether is 0.302 kg/m, but the braid is what the interference study counts on as part of the head
ground. See `waivers.json`. Electrically the tether is unremarkable: 0.05 dB per coaxial line at
2.94 MHz; 100 V peak at 100 W against a rating of 1,900 V r.m.s.; 84 mohm and 1.0 uH per gradient
pair, so the driver needs 11.1 V (Gx) and 15.5 V (Gy) for a 30 us edge at 8 A, against 20 V.

## Base unit (REQ-SYS-006)

7.85 kg, 9.0 L. Average 43 W (limit 50 W): console 6 W (10 W at most by its data sheet), RF
amplifier 15 W, gradient amplifier 10 W, the rest 12 W.

Peak with a 100 W amplifier at 45 % (the efficiency the basis names) and both gradient channels
at 8 A. A linear gradient stage draws the load current from its full rail, and the basis asks
for a driver of 20 V or more (REQ-GRD-003; this study's own edge calculation needs 15.5 V):

| gradient rail | RF pulse and both gradients at once | never at once |
|---|---|---|
| 20 V, the lowest the basis allows | 222 W + 320 W + 16 W over 88 %: **634 W** | 399 W |
| 21.5 V, with 1.5 V of headroom for the output stage (E) | 662 W | 426 W |
| 16 V, the rail of the system memo, below the basis | 562 W | 326 W |

The 600 W limit is **not met** if an RF pulse and both gradient pulses may coincide; it would
hold up to a rail of 18.1 V. In the sequence of the basis the phase-encoding pulses lie ahead of
the echo train and never coincide with an RF pulse, and then the peak is 399 W, but nothing in
the basis forbids a sequence in which they do. The first version of this study used the 16 V
rail and reported 562 W as met; the review of the package found the mismatch with the basis.

The 50 W average rests on an RF amplifier whose supply is gated off between pulses. A class A
part that is not gated draws its full supply continuously; for the 30 W bring-up amplifier that
would be about 150 W (24 V at about 6 A, a figure from memory of a data sheet that could not be
opened: UNVERIFIED) and the base unit would take about 170 W.

## Maser module (REQ-SYS-008) and partition (REQ-SYS-001)

11.3 kg without the steel can that the basis removed from the first build (the 12.3 kg it prints
still contains the 1.01 kg can), 74.2 W, 24 L. Air for a 5 K rise: 44.3 m3/h at an air density of
1.2 kg/m3, inside the 45 m3/h of the requirement; 53 m3/h at 1,600 m altitude.

Three units; the basis flags no maser in the imaging path; the console samples at 122.88 MS/s
(data sheet), 21 times the Nyquist rate the highest Larmor frequency needs, so no frequency
conversion is required. All three units together draw 119 W.

## Requirements

| id | result | verdict |
|---|---|---|
| REQ-SYS-001 | three units; direct sampling with a factor 21 in hand | met |
| REQ-SYS-002 | 1.481 kg nominal (1.368 to 1.593); 1.585 kg with the left-out items and a plastic front | met at this study's nominal |
| REQ-SYS-002 | 1.649 kg with the front cast in the former compound over the whole face; 1.652 kg with the second verification's items, the left-out items and a plastic front | **not met**, waiver |
| REQ-SYS-002 | 1.598 kg with the compound over the board outline only | met by 2 g |
| REQ-SYS-003 | 1.81 W | met as a sum; see S09 |
| REQ-SYS-005 | tether 0.357 kg/m (limit 0.30); gradient edge 15.5 V of 20 V | **mass not met**, waiver |
| REQ-SYS-006 | 43 W average | met |
| REQ-SYS-006 | 634 W peak with RF and both gradients at once on a 20 V rail (limit 600 W) | **not met**, waiver |
| REQ-SYS-006 | 399 W peak if they never coincide | met |
| REQ-SYS-008 | 44.3 m3/h | met |

## What this means for the design

- **Raise the tether limit to 0.38 kg/m or change the tether.** A lighter coaxial type for the
  two low-power lines (receive after the preamplifier, reference) would save about 0.08 kg/m;
  RG316 is excluded by its steel conductor, so this needs a non-magnetic thin cable to be found.
- **Decide the housing front and put it in the mass list.** The list of the basis and its
  thermal claim describe two different heads, and the front that helps the face most (the former
  compound over the whole face, 133 g) breaks the mass limit. The choices are: the compound over
  the board outline only (82 g, on the limit; S09 gives its thermal value), a lighter heat
  spreader, a lower RF limit, or a mass limit of 1.70 kg.
- **Peak power of the base unit**: either state in REQ-SYS-006 that RF and gradient pulses never
  coincide and make the sequencer enforce it (399 W), or raise the peak limit to 680 W for a 20 V
  linear gradient stage with headroom.
- **Add the capacitor card, the ground electrode and the contact frame to the list** (35 g).
- **Correct the cassette table**: 1.43 and 1.32 kg in the same frame with the items of the basis.
  The 7-along cassette is not a safe way to the 1.40 kg guideline.
- **State that the RF amplifier supply is gated**, or raise the base-unit average to cover a
  class A part.
- **Maser module mass**: 11.3 kg without the can.

A builder must weigh first, because no drawing fixes them: the housing with grip and bosses, the
tray, and one metre of the finished tether.
