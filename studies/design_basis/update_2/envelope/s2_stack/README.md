# Update 2, envelope, simulation 2: stack, power limit and mass

What each way of closing the stack between skin and magnet face costs in signal, what a lower RF
limit costs, and the mass list with every item. Everything here is a model or arithmetic on
volumes; nothing has been built, measured or weighed.

```text
python studies/design_basis/update_2/envelope/s2_stack/run.py            4 min, one thread
python studies/design_basis/update_2/envelope/s2_stack/run.py --quick    one stack, 30 s
python studies/design_basis/update_2/envelope/s2_stack/run.py --check    full run compared with results.json
```

Run it after `s1_front/run.py`: it reads the RF power that the chosen front holds from that
result.

## Model and its checks

The chief check c1 of the re-issue (plate of 64 cuboids, coil with the losses, inductance and B1
of the eddy-current network of the second verification, pulses rounded by the tank, protocol
search) is imported from the tree of the re-issue and called with another stack, power limit or
cassette. Only the part of c1 before its own validation section is executed.

| check | error | tolerance |
|---|---|---|
| c1 called from here at the stack of the re-issue against the stored c1 record, derated SNR at the four stations | 0 | 1e-6 |
| coil of c1 at the first-issue stack against the real-conductor solution of S03, B1 on the axis | 0.29 % | 0.5 % |
| the same, total resistance at the four station frequencies | 0.12 % | 1 % |
| stack of the re-issue: sum of its layers against 7.0 mm | 1e-16 | 1e-9 |
| chosen stack: sum of its layers against 7.0 mm | 0 | 1e-9 |
| mass list of the re-issue as c1 stored it against `sys_head_mass_budget_kg` | 0.011 % | 0.05 % |

The coil of S03 was solved for the first-issue stack (wire centre 1.20 mm, foil 4.5 mm behind
it). The chosen stack has the wire centre at 1.17 mm and the same 4.5 mm to the foil, so that
solution is 0.03 mm away from it.

## The stack of the re-issue against the process rules

| layer | mm | conflict |
|---|---|---|
| cover, in one piece with the housing front | 0.70 | below the smallest wall of every housing process (0.8 mm printed, 1.0 mm milled or cast) |
| screen comb, 35 um copper | 0.035 | S03 allows 18 um at most for a Q loss of 5 % |
| screen film and bond, enamel | 0.095 | - |
| wire radius; wire centre at 1.33 | 0.50 | - |
| former, wire centre to foil | 4.50 | one casting; nothing spreads the heat of the winding |
| RF foil, bond, solder mask | 0.11 | - |
| gradient board 0.6 mm (two copper layers of 70 um) and back mask | 0.625 | fewer makers offer 70 um copper on 0.6 mm (UNVERIFIED) |
| clearance and bond | 0.135 | smaller than the root-sum-square tolerance of the layers in front of it (0.15 mm) |
| cassette skin | 0.30 | - |
| **sum** | **7.000** | closes on paper, not as a build |

## The chosen stack

| layer | mm | tolerance | how it is made | smallest value of the process |
|---|---|---|---|---|
| cover film, polycarbonate | 0.50 | 0.05 | cut from stock film, bonded over a lap of 16 mm or more, backed by the cast skin | stock gauges from 0.25 mm (UNVERIFIED) |
| electrostatic screen on flex, up to two copper layers | 0.10 | 0.02 | flex circuit, 9 um copper on polyimide | 0.05 |
| bond | 0.025 | 0.01 | the casting | 0.025 |
| wire enamel | 0.045 | 0.005 | bought | - |
| wire, 1.0 mm (centre at **1.17 mm**) | 1.00 | 0.01 | bought, wound in the mould | - |
| bond | 0.03 | 0.01 | the casting | 0.025 |
| spreader sheet, aluminium nitride (1.70 to 2.335 mm) | 0.635 | 0.065 | bought as a 101.6 mm square substrate | 0.25 (data sheet) |
| foam backing around the 44 mm former disc | 3.335 | 0.10 | milled foam plate; disc cast in its hole | 1.0 |
| RF foil (front at **5.67 mm**) | 0.035 | 0.004 | bought | 0.035 (REQ-RFC-003) |
| bond, solder mask | 0.075 | 0.02 | film adhesive; board maker | 0.025 |
| gradient board: Gx copper at 5.815, core 0.46, Gy copper at 6.345 | 0.60 | 0.06 | board maker | 0.6 |
| solder mask, back | 0.025 | 0.01 | board maker | - |
| clearance, air | 0.295 | takes up the rest | the board is not bonded to the cassette | 0.16 (the tolerance it must take up) |
| cassette skin, glass-epoxy sheet | 0.30 | 0.03 | sheet bonded to the tray rim | 0.2 |
| **sum** | **7.000** | 0.147 root sum square, 0.41 worst case | | |

The cast skin between cover and sheet is 1.20 mm (smallest cast wall 1.0 mm). Every layer is at
or above the smallest value of its process, and the clearance is twice the root-sum-square
tolerance of the others. The magnet face does not move, so B0, the Larmor frequencies and the
gradient of the plate are unchanged.

## What each way of closing the stack costs (c1)

Derated SNR per root second and time to SNR 20 at 5 / 10 / 15 / 20 mm, 1.0 W average, 100 W peak.

| stack | wire centre; foil; magnet face (mm) | derated SNR per root second | time to SNR 20 (s) | eight-station profile (s) |
|---|---|---|---|---|
| re-issue | 1.33; 5.83; 7.00 | 28.9 / 12.6 / 5.30 / 2.09 | 0.48 / 2.5 / 14.2 / 91.7 | 84.2 |
| **chosen: film cover 0.50 mm** | **1.17; 5.67; 7.00** | **29.5 / 12.8 / 5.40 / 2.12** | **0.46 / 2.4 / 13.7 / 88.9** | **81.2** |
| printed cover 0.80 mm in one piece | 1.43; 5.93; 7.10 | 28.5 / 12.4 / 5.22 / 2.06 | 0.49 / 2.6 / 14.7 / 94.1 | 86.7 |
| milled or cast cover 1.00 mm in one piece | 1.63; 6.13; 7.30 | 27.6 / 12.0 / 5.06 / 1.92 | 0.53 / 2.8 / 15.6 / 109 | 95.1 |
| chosen front with a 0.8 mm gradient board | 1.17; 5.67; 7.20 | 29.3 / 12.8 / 5.36 / 2.11 | 0.47 / 2.5 / 13.9 / 90.0 | 82.3 |
| spreader sheet between cover and winding | 1.805; 6.305; 7.635 | 26.6 / 11.6 / 4.77 / 1.86 | 0.56 / 3.0 / 17.6 / 115 | 104.1 |

With the chosen stack B1 is 107.9 / 61.7 / 33.7 / 18.9 uT/A (re-issue 106.3 / 60.5 / 33.0 /
18.6), coil resistance and Q change by less than 0.1 %, and the gradient efficiencies are
9.74 / 5.60 / 2.84 / 1.32 mT/m/A (Gx) and 16.37 / 8.01 / 4.22 / 2.33 mT/m/A (Gy), 1.5 to 2.6 % above
the re-issue because both copper layers lie 0.16 mm nearer to the tissue.

## What the RF limit costs (chosen stack)

| average RF limit | derated SNR per root second at 20 mm | time to SNR 20 at 5 / 10 / 15 / 20 mm (s) | profile (s) |
|---|---|---|---|
| 1.0 W (kept) | 2.12 | 0.46 / 2.4 / 13.7 / 88.9 | 81.2 |
| 0.75 W | 2.10 | 0.46 / 2.4 / 13.7 / 90.3 | 81.6 |
| 0.60 W | 2.08 | 0.46 / 2.4 / 13.6 / 92.4 | 82.1 |
| 1.25 W (information) | 2.12 | 0.46 / 2.4 / 13.7 / 89.3 | 81.3 |

Only the deepest station runs at the limit. Lowering it from 1.0 to 0.6 W costs 4 % of scan time
at 20 mm and nothing elsewhere; raising it gains nothing, because the repetition times that the
protocol search tries do not use the extra power. No station becomes useless at any limit
between 0.6 and 1.0 W.

## Mass

List of the re-issue: 1.586 kg. It lists 49.7 g for a front that weighs 117 g as worded, and
lacks the stops for the drop (22 g), the ground electrode (5 g), the contact frame (20 g) and
the second sensor (2 g): **1.70 kg** with every item (1.67 to 1.75).

| item, g | low | nominal | high |
|---|---|---|---|
| magnet, 64 cubes | 983.7 | 983.7 | 996.3 |
| tray and lid | 57.5 | 57.5 | 63.3 |
| joint film and adhesive | 2.5 | 2.5 | 2.8 |
| RF coil | 3.0 | 3.0 | 3.3 |
| electrostatic screen | 2.1 | 2.1 | 2.3 |
| RF foil and 0.6 mm gradient board | 14.5 | 14.5 | 16.0 |
| front-end board with can and one capacitor card | 38.2 | 38.2 | 42.0 |
| conductive lining of the housing | 11.0 | 11.0 | 12.1 |
| fasteners | 20.0 | 20.0 | 22.0 |
| strain relief, wiring, sensors, reference coil | 50.0 | 50.0 | 55.0 |
| cover film 0.50 mm | 8.2 | 8.2 | 8.2 |
| cast skin, cover to sheet, whole face | 30.2 | 30.2 | 34.7 |
| spreader sheet, aluminium nitride 101.6 x 101.6 x 0.635 mm | 21.6 | 21.6 | 24.6 |
| former disc 44 mm, sheet to foil | 10.1 | 10.1 | 11.7 |
| foam backing | 1.8 | 4.1 | 7.4 |
| housing shell 2.4 mm, 118 x 116 x 38 mm, with ribs, bosses and grip | 110.0 | 120.0 | 135.0 |
| elastomer end stops 3.6 mm and side stops 2.6 mm | 12.9 | 21.9 | 26.2 |
| ground-contact electrode and its lead | 3.0 | 5.0 | 10.0 |
| strap or contact frame against motion | 0.0 | 20.0 | 40.0 |
| second temperature sensor, lacquer on the lining | 1.0 | 2.0 | 4.0 |
| tether carried by the hand, 0.4 m | 150.0 | 150.0 | 150.0 |
| **total, kg** | **1.531** | **1.576** | **1.667** |

Limit 1.60 kg: met at the nominal value with 24 g in hand. Low and high are the lightest and the
heaviest build of every item at once, not a statistical range; the heaviest build is over the
limit, as it was in the re-issue, so every part is weighed before the cassette is closed. The
items carried over from the re-issue are estimates of the second verification; the housing shell
is the largest uncertain item.

The reserve is the cassette with 7 cubes along B0: 1.46 kg in the same frame, at 29.4 / 12.2 /
4.97 / 1.91 of derated SNR per root second, 0.46 / 2.7 / 16.2 / 110 s to SNR 20 and 96.7 s for
the profile (19 % longer).

## What this means for the design

1. Cover: a bonded film of 0.50 mm, not a wall of the housing. It is the only way found that
   closes the stack with the magnet face at 7.0 mm; a printed cover costs 6 % of scan time at
   20 mm, a milled or cast one 22 %.
2. The clearance at the cassette becomes 0.295 mm of air. The board is not bonded to the
   magnet, which is also what the ringing study asks for.
3. Keep the 1.0 W limit if the front holds it (simulation 1): a lower limit is cheap, but
   nothing is gained by giving power away.
4. The mass closes only with the shell-and-stops housing; the margin is 24 g.

A builder must weigh first: the housing shell with its grip, the tray, the tether per metre. The
thickness rule for thin insulation in IEC 60601-1 was not opened (UNVERIFIED): if 0.50 mm of
film is not accepted as solid insulation, the 0.75 mm gauge takes 0.25 mm of the clearance.
