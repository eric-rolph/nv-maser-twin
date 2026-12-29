"""Housing walls of the head against the 400 mT limit: own model of REQ-SAF-003 (support for finding X06 of d3).

Run (repository root, about 20 s, one thread):
    .venv/Scripts/python.exe studies/design_basis/_verify_basis_document/d7_wall_margin/run.py

Model (M): 64 cubes of 12.7 mm at a pitch of 12.75 mm (8 along B0 = x, 8 across = y, 1 deep = z), uniformly magnetised
along x, built here with magpylib (a general library; nothing of the chief's or the panel's code is used).  The field
scales with the remanence, so one map serves every Br.  For a housing with a wall w_p at the two pole ends and w_o on
the other faces, the largest |B| is searched on every outer face of the box (pole ends, sides, back) on a 0.25 mm grid
that includes the edges and corners of the box, and the wall is found at which that maximum is 400 mT.

Distances are measured from the faces of the cubes.  The chief's check c1 measures the pole-end wall from the pitch
envelope (0.025 mm further out) and searches the pole-end plane and the back plane only.

Writes results.json next to this file.
"""
import os
import sys
import time

import numpy as np
from scipy import optimize

import magpylib as magpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import vdoc                                           # noqa: E402

t0 = time.time()
MM = 1e-3
CUBE, PITCH, NX, NY = 12.7 * MM, 12.75 * MM, 8, 8
A, B, Cz = (NX * PITCH - 0.05 * MM) / 2, (NY * PITCH - 0.05 * MM) / 2, CUBE / 2      # half sizes of the cube block
STEP = 0.25 * MM


def plate(br):
    cubes = [magpy.magnet.Cuboid(polarization=(br, 0, 0), dimension=(CUBE, CUBE, CUBE), position=((i - (NX - 1) / 2) * PITCH, (j - (NY - 1) / 2) * PITCH, 0.0))
             for i in range(NX) for j in range(NY)]
    return magpy.Collection(*cubes)


UNIT = plate(1.0)                                                # field per tesla of remanence


def bmax(points):
    return float(np.linalg.norm(UNIT.getB(points), axis=1).max())


def grid(lo, hi):
    n = int(round((hi - lo) / STEP)) + 1
    return np.linspace(lo, hi, n)


def face_points(face, wp, wo):
    """Points on one outer face of the box |x| <= A + wp, |y| <= B + wo, z >= -(Cz + wo); the front (skin side) is not a wall."""
    xs, ys = grid(0.0, A + wp), grid(0.0, B + wo)               # one quadrant is enough (the field magnitude is symmetric)
    zs = grid(-(Cz + wo), Cz + wo)
    if face == "pole_end":
        yy, zz = np.meshgrid(ys, zs, indexing="ij")
        return np.column_stack([np.full(yy.size, A + wp), yy.ravel(), zz.ravel()])
    if face == "side":
        xx, zz = np.meshgrid(xs, zs, indexing="ij")
        return np.column_stack([xx.ravel(), np.full(xx.size, B + wo), zz.ravel()])
    if face == "back":
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        return np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, -(Cz + wo))])
    raise ValueError(face)


def worst(face, wp, wo):
    return bmax(face_points(face, wp, wo))


def wall_for(face, br, other):
    """Wall on the given face at which its largest field is 400 mT, the other wall held at 'other'."""
    if face == "pole_end":
        f = lambda w: br * worst("pole_end", w, other) - 0.400   # noqa: E731
    else:
        f = lambda w: br * worst(face, other, w) - 0.400         # noqa: E731
    return float(optimize.brentq(f, 0.5 * MM, 15 * MM, xtol=1e-7)) / MM


out = dict(script="studies/design_basis/_verify_basis_document/d7_wall_margin/run.py", magpylib=magpy.__version__, grid_mm=STEP / MM,
           block_half_sizes_mm=[round(A / MM, 3), round(B / MM, 3), round(Cz / MM, 3)])

# 1 validation against published numbers of the chief's result file (read as data): field on the axis at 10 mm of depth, and the largest field on the skin plane
import json                                                     # noqa: E402
c1 = json.loads(vdoc.read(os.path.join(vdoc.CHIEF, "c1_baseline_head", "results.json")))["cassettes"]["8x8x1"]
b_axis = [1.45 * float(np.linalg.norm(UNIT.getB(np.array([0.0, 0.0, Cz + 7.0 * MM + d * MM])))) * 1e3 for d in (5, 10, 15, 20)]
out["validation"] = dict(b0_on_axis_mT_own=[round(b, 3) for b in b_axis], b0_on_axis_mT_c1=[round(b, 3) for b in c1["A_axis"]["b0_mT"]],
                         worst_rel_diff=max(abs(a / b - 1) for a, b in zip(b_axis, c1["A_axis"]["b0_mT"])))

# 2 the walls of the requirement, at three remanences
res = {}
for br in (1.42, 1.45, 1.48):
    key = "Br_%.2f_T" % br
    res[key] = dict(
        largest_field_mT_with_walls_5p0_and_2p6=dict(pole_end=round(br * worst("pole_end", 5.0 * MM, 2.6 * MM) * 1e3, 1), side=round(br * worst("side", 5.0 * MM, 2.6 * MM) * 1e3, 1),
                                                    back=round(br * worst("back", 5.0 * MM, 2.6 * MM) * 1e3, 1)),
        wall_for_400_mT_mm=dict(pole_end=round(wall_for("pole_end", br, 2.6 * MM), 3), side=round(wall_for("side", br, 5.0 * MM), 3), back=round(wall_for("back", br, 5.0 * MM), 3)))
out["walls"] = res
hw = c1["C_static_field"]["housing_wall"]
out["c1"] = dict(pole_end_mm=round(hw["pole_end"]["wall_for_400_mT_mm"], 3), back_mm=round(hw["back"]["wall_for_400_mT_mm"], 3),
                 note="c1 measures the pole-end wall from the pitch envelope (cube face + 0.025 mm) and searches a rectangle on the pole-end plane and on the back plane")
# where the maximum sits on the back face at 2.6 mm
pts = face_points("back", 5.0 * MM, 2.6 * MM)
bm = np.linalg.norm(UNIT.getB(pts), axis=1)
k = int(bm.argmax())
out["location_of_the_maximum_on_the_back_face_mm"] = [round(float(v) / MM, 2) for v in pts[k]]
pts = face_points("side", 5.0 * MM, 2.6 * MM)
bm = np.linalg.norm(UNIT.getB(pts), axis=1)
k = int(bm.argmax())
out["location_of_the_maximum_on_the_side_face_mm"] = [round(float(v) / MM, 2) for v in pts[k]]
# remanence at which the stated walls give exactly 400 mT
out["remanence_T_at_which_the_stated_walls_give_400_mT"] = dict(pole_end=round(0.400 / worst("pole_end", 5.0 * MM, 2.6 * MM), 4), side=round(0.400 / worst("side", 5.0 * MM, 2.6 * MM), 4),
                                                              back=round(0.400 / worst("back", 5.0 * MM, 2.6 * MM), 4))
out["runtime_s"] = round(time.time() - t0, 1)
vdoc.dump_json(os.path.join(HERE, "results.json"), out)
print(json.dumps(out, indent=1))
