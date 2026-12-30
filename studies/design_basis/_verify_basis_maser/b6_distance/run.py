"""b6 - verifier M: the distance rule between the imaging head and the maser module (design basis
REQ-SYS-007, DB-24, IF-06, section 3.4 "Placement", T-M11, T-M13).

The head magnet (plate of 8 x 8 x 1 N52 cubes of 12.7 mm on a 12.75 mm pitch, all magnetised along one
in-plane direction, Br 1.45 T as in the chief's check c1) is rebuilt with this verifier's own block-field
code.  The quantity that matters for the maser is the change of the field magnitude at the diamond,
that is the component of the stray field along the 452 mT bias field.

  A  dipole moment of the plate; the 7- and 6-along cassettes
  B  exact stray field on a sphere of directions at 2.0, 2.97, 3.0 and 3.2 m against the point dipole;
     largest swing of the field magnitude at the diamond over every direction of the head, every
     orientation of the module and any reorientation of the head; second-order and gradient terms
  C  distance for a swing of 2.3 uT without a can and behind cans of small-signal factor 4.1 and 6.2;
     swing at 3.2 m and at 2.0 m behind a factor-4.1 can
  D  the shielding factor of the can as specified (1.5 mm steel, 70 mm inner radius) from the exact
     shell formulas for an infinite cylinder in a transverse field and for a sphere

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b6_distance/run.py   (seconds)
Writes results.json next to this file.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vbm  # noqa: E402

BR, CUBE, PITCH = 1.45, 12.7e-3, 12.75e-3
B_MASER = 0.452096
BUDGET = 2.3e-6
res: dict = {"script": "studies/design_basis/_verify_basis_maser/b6_distance/run.py",
             "inputs": {"Br_T": BR, "cube_m": CUBE, "pitch_m": PITCH, "maser_field_T": B_MASER, "budget_T": BUDGET}}


def plate(n_along, n_across=8):
    cs = [[(i - (n_along - 1) / 2) * PITCH, (j - (n_across - 1) / 2) * PITCH, 0.0] for i in range(n_along) for j in range(n_across)]
    return vbm.Bars(cs, np.tile(np.eye(3), (len(cs), 1, 1)), [CUBE / 2] * 3, [BR, 0.0, 0.0])


# ------------------------------------------------------------------ A dipole moments
A = {}
for n_along in (8, 7, 6):
    p = plate(n_along)
    m = p.moment()
    A[f"{n_along}_along"] = {"cubes": len(p), "moment_Am2": float(np.linalg.norm(m)), "by_hand_Am2": len(p) * CUBE**3 * BR / vbm.MU0,
                             "mass_kg_at_15p37_g_per_cube": len(p) * 15.37e-3}
A["basis_Am2"] = 151.3
res["A_dipole_moment"] = A
M8 = A["8_along"]["moment_Am2"]

# ------------------------------------------------------------------ B exact stray field against the dipole, worst orientation
head = plate(8)
# directions on a sphere (Fibonacci lattice)
N_DIR = 4000
k = np.arange(N_DIR) + 0.5
zz = 1 - 2 * k / N_DIR
ph = math.pi * (1 + 5**0.5) * k
dirs = np.column_stack([np.sqrt(1 - zz * zz) * np.cos(ph), np.sqrt(1 - zz * zz) * np.sin(ph), zz])
dirs = np.vstack([dirs, [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1]]])
Bsec = {}
for d in (2.0, 2.97, 3.0, 3.2):
    b = head.field(dirs * d)
    mag = np.linalg.norm(b, axis=1)
    i = int(np.argmax(mag))
    dip = 2e-7 * M8 / d**3
    on_axis = float(np.linalg.norm(head.field(np.array([[d, 0, 0]]))))
    # the head reversed in place: field -b.  With the bias field along the stray field (worst orientation of the module)
    # the magnitude at the diamond swings by exactly 2 |b|; with the bias field across it, only in second order.
    worst = 2 * mag.max()
    across = float(math.hypot(B_MASER, mag.max()) - B_MASER)
    grad = 3 * on_axis / d                                   # |dB/dr| on the axis
    Bsec[f"{d} m"] = dict(largest_field_uT=float(mag.max() * 1e6), direction_of_the_largest_field=[float(v) for v in dirs[i]],
                          on_the_magnetisation_axis_uT=on_axis * 1e6, point_dipole_on_axis_uT=dip * 1e6, exact_over_dipole=on_axis / dip,
                          smallest_field_over_directions_uT=float(mag.min() * 1e6),
                          largest_swing_on_reversal_uT=float(worst * 1e6), swing_from_the_point_dipole_uT=4e-7 * M8 / d**3 * 1e6,
                          change_of_magnitude_if_the_bias_field_is_across_the_stray_field_uT=across * 1e6,
                          tilt_of_the_bias_field_urad=float(mag.max() / B_MASER * 1e6),
                          spread_over_3mm_from_the_gradient_uT=grad * 3e-3 * 1e6)
res["B_stray_field"] = Bsec

# ------------------------------------------------------------------ C the rule
def swing(d, s=1.0, m=M8):
    return 4e-7 * m / d**3 / s


def distance(s=1.0, m=M8, budget=BUDGET):
    return (4e-7 * m / (s * budget)) ** (1 / 3)


FWHM_HZ = 1 / (math.pi * 0.5e-6)
capture = FWHM_HZ / 2 / vbm.GAMMA_HZ_PER_T
C = {
    "swing_uT": {"3.2 m, no can": swing(3.2) * 1e6, "3.0 m, no can": swing(3.0) * 1e6, "2.0 m, no can": swing(2.0) * 1e6,
                 "2.0 m, can factor 4.1": swing(2.0, 4.1) * 1e6, "2.0 m, can factor 6.2": swing(2.0, 6.2) * 1e6,
                 "1.0 m, no can": swing(1.0) * 1e6, "1.0 m, can factor 4.1": swing(1.0, 4.1) * 1e6},
    "distance_for_2p3_uT_m": {"no can": distance(), "can factor 4.1": distance(4.1), "can factor 6.2": distance(6.2),
                              "7-along cassette, no can": distance(m=A["7_along"]["moment_Am2"]), "6-along cassette, no can": distance(m=A["6_along"]["moment_Am2"])},
    "margin_at_the_required_distances": {"3.2 m: budget over swing": BUDGET / swing(3.2), "2.0 m behind a 4.1 can: budget over swing": BUDGET / swing(2.0, 4.1),
                                         "3.2 m over the 2.3 uT distance": 3.2 / distance(), "2.0 m over the 2.3 uT distance behind 4.1": 2.0 / distance(4.1)},
    "line_shift_kHz": {"3.2 m, no can": swing(3.2) * vbm.GAMMA_HZ_PER_T / 1e3, "2.0 m, can factor 4.1": swing(2.0, 4.1) * vbm.GAMMA_HZ_PER_T / 1e3,
                       "limit_of_T_M11": BUDGET * vbm.GAMMA_HZ_PER_T / 1e3},
    "capture_range_uT": capture * 1e6,
    "swing_over_the_capture_range": {"3.2 m": swing(3.2) / capture, "2.0 m, no can": swing(2.0) / capture, "1.0 m, can 4.1": swing(1.0, 4.1) / capture},
    "smallest_can_factor_that_meets_the_budget_at_2p0_m": swing(2.0) / BUDGET,
    "basis": "3.2 m without a can (swing 1.85 uT); 2.0 m behind a can of measured factor 4.1 or more; 2.3 uT at 2.97 m and 1.86 m",
}
res["C_rule"] = C

# ------------------------------------------------------------------ D the can
def cylinder_transverse(mu, a, b):
    """Infinite cylindrical shell, inner radius a, outer radius b, uniform transverse field: exact."""
    return ((mu + 1) ** 2 * b * b - (mu - 1) ** 2 * a * a) / (4 * mu * b * b)


def sphere(mu, a, b):
    """Spherical shell: exact."""
    return ((2 * mu + 1) * (mu + 2) - 2 * (mu - 1) ** 2 * (a / b) ** 3) / (9 * mu)


a_in, wall = 70e-3, 1.5e-3
Dsec = {"can": "1.5 mm low-carbon steel, 70 mm inner radius", "rows": {}}
for mu in (150.0, 300.0, 500.0, 1000.0, 2766.0):
    Dsec["rows"][str(int(mu))] = {"cylinder_transverse": cylinder_transverse(mu, a_in, a_in + wall), "sphere": sphere(mu, a_in, a_in + wall)}
Dsec["thin_wall_limits_mu_300"] = {"cylinder": 1 + 300.0 * wall / (2 * a_in), "sphere": 1 + 2 * 300.0 * wall / (3 * a_in)}
Dsec["permeability_needed_for_factor_4p1_cylinder"] = float(np.interp(4.1, [cylinder_transverse(m, a_in, a_in + wall) for m in np.linspace(100, 600, 501)], np.linspace(100, 600, 501)))
Dsec["basis"] = "factor 4.1 to 6.2 for an initial permeability of 300 to 500 (verifier of the magnet memo); the basis asks for a measured factor of at least 4.1"
res["D_can"] = Dsec

with open(HERE / "results.json", "w", encoding="utf-8", newline="\n") as fh:
    json.dump(res, fh, indent=1)
for key in ("A_dipole_moment", "B_stray_field", "C_rule", "D_can"):
    print(key, json.dumps(res[key], indent=0).replace("\n", " "))
