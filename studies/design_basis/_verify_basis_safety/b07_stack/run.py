"""b07 - does the stack of section 3.1 / REQ-PLT-004 fit with real thicknesses, and what does the smallest change cost?

Stack of the basis, measured from the skin: cover 0.7 mm, wire centre 1.2 mm (1.0 mm wire), RF foil at 5.7 mm (35 um),
gradient board at 6.4 mm, magnet face at 7.0 mm (+-0.2 mm); joints between cubes 0.05 mm (0.10 mm at most).

  A  the stack with real layers (thicknesses are E, from common materials): where the items collide
  B  cost of the smallest changes, from my own field models: B1 per ampere when the wire plane moves back by the
     screen and its insulation; B0 and gradient when the magnet face moves back; (gradient layers: see b06)
  C  joints: sensitivity of B0 and of the gradient to the joints along and across B0 separately; the joint between
     chains that cubes of +-0.1 mm (as bought) or +-0.05 mm (sorted) allow (Monte Carlo, fixed seed)
  D  depth of the housing
Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_safety/b07_stack/run.py   (about 5 s)
Writes results.json next to this file.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bslib as b  # noqa: E402

t0 = time.time()
mm = 1e-3
res = {"script": "studies/design_basis/_verify_basis_safety/b07_stack/run.py"}

# ------------------------------------------------------------------ A stack with real layers
layers = [  # name, thickness mm (low, nominal, high), note
    ("cover (solid insulation of the applied part)", (0.65, 0.70, 0.75), "basis 0.7 +- 0.05; at least 0.4 mm by IEC 60601-1 8.8.2 (read)"),
    ("electrostatic screen, copper comb", (0.018, 0.035, 0.035), "basis: on flex between coil and cover"),
    ("flex base film and bond under the comb", (0.025, 0.050, 0.075), "E: 25 um polyimide plus 25 um adhesive"),
    ("wire enamel, one side (grade 2 on 1.0 mm)", (0.035, 0.045, 0.047), "E"),
    ("wire radius", (0.50, 0.50, 0.50), "1.0 mm solid copper"),
]
front = {k: sum(layer[1][i] for layer in layers) for i, k in enumerate(("low", "nominal", "high"))}
board_stack = lambda t_board: 0.035 + 0.05 + t_board + 2 * 0.025          # foil, bond, board with its two solder masks
A_ = {
    "wire_centre_behind_skin_mm": front, "basis_mm": 1.2,
    "excess_over_REQ_RFC_002_mm": {k: v - 1.2 for k, v in front.items()},
    "cover_thickness_that_would_keep_the_wire_centre_at_1p2_mm": {k: 0.70 - (v - 1.2) for k, v in front.items()},
    "space_between_foil_plane_5p7_and_magnet_face_7p0_mm": 1.30,
    "foil_bond_board_and_masks_mm": {f"{t} mm board": board_stack(t) for t in (0.6, 0.8, 1.0, 1.2)},
    "left_for_insulation_clearance_and_any_cassette_skin_mm": {f"{t} mm board": 1.30 - board_stack(t) for t in (0.6, 0.8, 1.0, 1.2)},
    "stack_tolerance_root_sum_square_mm": math.sqrt(0.05**2 + 0.10**2 + 0.02**2 + 0.10**2 + 0.05**2),
    "stack_tolerance_terms": "cover 0.05, cast former 0.10, bond lines 0.02, board thickness 10 % of 1.0 mm, flatness of the cube faces 0.05 (E); "
                             "REQ-PLT-004 allows +-0.2",
    "findings": [
        "wire and cover: 0.7 mm cover plus 0.5 mm wire radius is exactly the 1.2 mm of REQ-RFC-002; the screen that the basis puts between "
        "cover and coil, its base film and the wire enamel need 0.08 to 0.16 mm that the stack does not have",
        "Gx and Gy overlap in plan and need the two copper layers of the board; they cannot both lie in the plane at 6.4 mm (b06 gives the "
        "efficiencies on the real planes)",
        "between the board and the magnet face 0.17 mm (1.0 mm board), 0.37 mm (0.8 mm) or 0.57 mm (0.6 mm) remain: an exchangeable cassette "
        "can have no wall of its own on that side with a 1.0 mm board, and a 1.2 mm board does not fit at all",
        "the former is 5.0 mm from cover to foil with the wire tangent to the cover: consistent with '44 mm x 5 mm' and with '4.5 mm behind the wire centre'",
    ]}
res["A_stack"] = A_
print("A wire centre", {k: round(v, 3) for k, v in front.items()}, "| left behind the board", {k: round(v, 3) for k, v in A_["left_for_insulation_clearance_and_any_cassette_skin_mm"].items()})

# ------------------------------------------------------------------ B cost of the smallest changes
RT = np.array([9.0, 11.25, 13.5, 15.75, 18.0]) * mm
DEPTHS = (5, 10, 15, 20)


def b1(z_wire, z_shield):
    zi = 2 * z_shield - z_wire
    return np.array([sum(b.loop_b(np.array([0.0]), d * mm, a, z_wire)[1][0] - b.loop_b(np.array([0.0]), d * mm, a, zi)[1][0] for a in RT) for d in DEPTHS])


def coil_L(z_wire, z_shield):
    tot = 0.0
    for i, ai in enumerate(RT):
        for j, aj in enumerate(RT):
            tot += (b.loop_self(ai, 0.5 * mm) if i == j else b.loop_mutual(ai, aj, 0.0)) - b.loop_mutual(ai, aj, 2 * abs(z_shield - z_wire))
    return tot


base = b1(-1.2 * mm, -5.7 * mm)
B_ = {"B1_uT_per_A_basis_stack": (base * 1e6).tolist(), "wire_plane_moved_back": {}}
for label, zw, zs in (("wire centre 1.33 mm, foil stays at 5.7 mm", -1.33, -5.7), ("wire centre 1.33 mm, foil at 5.83 mm (4.5 mm kept)", -1.33, -5.83),
                      ("wire centre 1.28 mm (thin flex, foil at 5.7 mm)", -1.28, -5.7), ("wire centre 1.36 mm, foil stays at 5.7 mm", -1.36, -5.7)):
    v = b1(zw * mm, zs * mm)
    B_["wire_plane_moved_back"][label] = {"B1_change_percent": ((v / base - 1) * 100).tolist(), "inductance_change_percent": (coil_L(zw * mm, zs * mm) / coil_L(-1.2 * mm, -5.7 * mm) - 1) * 100}
    print("B", label, np.round((v / base - 1) * 100, 2), "% B1;", "L %+.2f %%" % B_["wire_plane_moved_back"][label]["inductance_change_percent"])


def axis(nx=8, ny=8, jx=0.05, jy=0.05, standoff=7.0):
    c = b.plate_cubes(nx, ny, jx * mm, jy * mm, standoff * mm)
    hh = 0.05 * mm
    f = lambda z: np.linalg.norm(b.cuboid_bx(np.stack([0 * z, 0 * z, z], 1), c, (b.CUBE,) * 3, b.BR_N52), axis=1)
    z = np.array(DEPTHS, float) * mm
    return f(z), np.abs(f(z + hh) - f(z - hh)) / (2 * hh)


b0, g0 = axis()
B_["plate_axis_basis"] = {"B0_mT": (b0 * 1e3).tolist(), "gradient_T_per_m": g0.tolist(), "larmor_MHz": (b0 * b.GAMMA_BAR / 1e6).tolist(),
                          "basis_B0_mT": [68.97, 63.33, 57.34, 51.34], "basis_gradient_T_per_m": [1.061, 1.177, 1.209, 1.181]}
B_["magnet_face_moved_back"] = {}
for so in (7.13, 7.2, 7.3, 8.0):
    bb, gg = axis(standoff=so)
    B_["magnet_face_moved_back"][f"{so} mm"] = {"B0_change_percent": ((bb / b0 - 1) * 100).tolist(), "gradient_change_percent": ((gg / g0 - 1) * 100).tolist(),
                                              "larmor_change_kHz": ((bb - b0) * b.GAMMA_BAR / 1e3).tolist()}
    print("B magnet face %.2f mm: B0 %s %%, gradient %s %%" % (so, np.round((bb / b0 - 1) * 100, 2), np.round((gg / g0 - 1) * 100, 2)))
res["B_cost_of_changes"] = B_

# ------------------------------------------------------------------ C joints
C_ = {"sensitivity_at_5_10_15_20_mm_percent": {}}
for label, jx, jy in (("joints along B0 0.10 mm (across 0.05)", 0.10, 0.05), ("joints across B0 0.10 mm (along 0.05)", 0.05, 0.10), ("all joints 0.10 mm", 0.10, 0.10),
                      ("cubes that touch", 0.0, 0.0), ("across 0.089 mm (sorted cubes, see below)", 0.05, 0.089), ("across 0.128 mm (cubes as bought)", 0.05, 0.128)):
    bb, gg = axis(jx=jx, jy=jy)
    C_["sensitivity_at_5_10_15_20_mm_percent"][label] = {"B0": ((bb / b0 - 1) * 100).tolist(), "gradient": ((gg / g0 - 1) * 100).tolist()}
    print("C", label, "B0", np.round((bb / b0 - 1) * 100, 2), "gradient", np.round((gg / g0 - 1) * 100, 2))
rng = np.random.default_rng(20261229)
mc = {}
for tol in (0.10, 0.05, 0.02):
    w = 12.7 + rng.uniform(-tol, tol, size=(20000, 8))          # widths of the eight cubes of one chain, registered on one side
    gap = 0.05 + (w.max(axis=1, keepdims=True) - w)             # film plus the lag of each cube behind the widest one
    mc[f"cube size +-{tol} mm"] = {"mean_joint_between_chains_mm": float(gap.mean()), "largest_joint_in_a_chain_mean_mm": float(gap.max(axis=1).mean()),
                                   "share_of_joints_above_0p10_mm": float((gap > 0.10).mean()),
                                   "chain_length_spread_rms_mm": float(w.sum(axis=1).std())}
C_["joint_between_chains_from_cube_size"] = mc
C_["note"] = ("head-to-tail joints are set by the film (0.05 mm).  Chains registered on one flat side meet the next chain at their widest cube, so the "
              "joint between chains is the film plus the lag of each cube behind the widest: closed form 0.05 + tol (n - 1) / (n + 1) for n = 8")
C_["basis"] = "REQ-PLT-003: 0.05 nominal, 0.10 max; c1: -2.0 % B0 and -3.4 % gradient per 0.1 mm at 10 mm"
res["C_joints"] = C_
print("C joints from cube size", {k: {a: round(x, 3) for a, x in v.items()} for k, v in mc.items()})

# ------------------------------------------------------------------ D depth of the housing
depth = {"stack to the magnet face": 7.0, "magnet": 12.7, "tray floor": 2.0, "clearance": 0.5, "front-end board": 1.6,
         "tallest parts on it (capacitor card with contacts, can)": 9.0, "clearance to the wall": 1.0, "back wall": 2.6}
res["D_housing_depth_mm"] = dict(depth, total=sum(depth.values()), housing=38.0, spare=38.0 - sum(depth.values()))
print("D depth %.1f of 38.0 mm" % sum(depth.values()))

res["runtime_s"] = time.time() - t0
b.dump(HERE / "results.json", res)
print("done in %.1f s" % res["runtime_s"])
