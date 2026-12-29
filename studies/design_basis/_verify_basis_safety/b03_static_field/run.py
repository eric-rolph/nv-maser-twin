"""b03 - static-field exposure of the imaging head (REQ-SAF-003, REQ-SAF-009, REQ-PLT-010, risk R18).

Own closed-form field of the 64 cubes (bslib.cuboid_bx, validated in b00).  Skin plane z = 0, magnet face at
z = -7.0 mm, magnetisation along x.

  A  largest |B| on the skin plane; field on bare faces at several distances (the "0.97 T" of the basis is the
     value 0.2 mm outside a pole face on the chief's grid)
  B  wall thickness for 400 mT: pole ends, sides, back; largest field on the outer box of a housing with the walls
     of REQ-SAF-003, face by face, and on the housing as drawn (126 x 118 x 38 mm)
  C  distances of the 0.5, 1 and 3 mT contours from the magnet centre along the three axes and in the worst
     of 2,000 directions
  D  distance at which soft steel objects are pulled with their own weight (ball, 5:1 object, 20:1 needle)
  E  limits read by me in ICNIRP 2009 (recorded here as constants with their place in the text)
Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_safety/b03_static_field/run.py   (about 2 min, 2 threads)
Writes results.json next to this file.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bslib as b  # noqa: E402

t0 = time.time()
MU0, mm, J, A = b.MU0, 1e-3, b.BR_N52, b.CUBE
C = b.plate_cubes(8, 8)
HX = 8 * 12.75 * mm / 2 - 0.025 * mm          # half length along x to the pole face
HY = HX
Z_FACE, Z_BACK = -7.0 * mm, -7.0 * mm - A
Z_MID = 0.5 * (Z_FACE + Z_BACK)
res = {"script": "studies/design_basis/_verify_basis_safety/b03_static_field/run.py"}


def bmag(p):
    return np.linalg.norm(b.cuboid_bx(np.atleast_2d(p), C, (A,) * 3, J), axis=1)


def grid(u, v, fixed_axis, fixed):
    U, V = np.meshgrid(u, v, indexing="ij")
    p = np.zeros((U.size, 3))
    o = [k for k in range(3) if k != fixed_axis]
    p[:, fixed_axis] = fixed
    p[:, o[0]], p[:, o[1]] = U.ravel(), V.ravel()
    return p


def max_on(p):
    v = bmag(p)
    k = int(np.argmax(v))
    return float(v[k]), (p[k] / mm).round(2).tolist()


def refine_max(fixed_axis, fixed, u_rng, v_rng, coarse=0.5 * mm, fine=0.05 * mm, where=False):
    """Largest |B| on a plane: coarse grid, then a fine grid of +-1 mm around the three best coarse points.

    |B| is symmetric in x and in y, so the callers pass one quadrant.
    """
    u = np.arange(u_rng[0], u_rng[1] + 1e-9, coarse)
    v = np.arange(v_rng[0], v_rng[1] + 1e-9, coarse)
    p = grid(u, v, fixed_axis, fixed)
    val = bmag(p)
    best, loc = float(val.max()), p[int(np.argmax(val))]
    o = [k for k in range(3) if k != fixed_axis]
    for k in np.argsort(val)[-3:]:
        uu = np.arange(p[k, o[0]] - 1 * mm, p[k, o[0]] + 1 * mm + 1e-9, fine)
        vv = np.arange(p[k, o[1]] - 1 * mm, p[k, o[1]] + 1 * mm + 1e-9, fine)
        pf = grid(uu, vv, fixed_axis, fixed)
        vf = bmag(pf)
        if vf.max() > best:
            best, loc = float(vf.max()), pf[int(np.argmax(vf))]
    return (best, (loc / mm).round(2).tolist()) if where else best


# ------------------------------------------------------------------ A skin plane and bare faces
skin, where = refine_max(2, 0.0, (0.0, HX + 10 * mm), (0.0, HY + 10 * mm), coarse=0.25 * mm, fine=0.02 * mm, where=True)
Aout = {"largest_B_on_skin_plane_mT": skin * 1e3, "at_mm": where, "B_on_axis_at_the_skin_mT": float(bmag([[0, 0, 0]])[0] * 1e3)}
bare = {}
for d in (0.05, 0.1, 0.2, 0.5, 1.0):
    v, w = refine_max(0, HX + d * mm, (0.0, HY + 3 * mm), (Z_MID, Z_MID + 9 * mm), coarse=0.25 * mm, fine=0.01 * mm, where=True)
    bare[f"{d} mm outside a pole face"] = {"largest_B_T": v, "at_mm": w}
bare["centre of a pole face of a middle chain, 0.2 mm outside, T"] = float(bmag([[HX + 0.2 * mm, 6.375 * mm, Z_MID]])[0])
v, w = refine_max(2, Z_FACE + 0.2 * mm, (0.0, HX + 3 * mm), (0.0, HY + 3 * mm), coarse=0.25 * mm, fine=0.01 * mm, where=True)
bare["0.2 mm outside the large face"] = {"largest_B_T": v, "at_mm": w}
v, w = refine_max(1, HY + 0.2 * mm, (0.0, HX + 3 * mm), (Z_MID, Z_MID + 9 * mm), coarse=0.25 * mm, fine=0.01 * mm, where=True)
bare["0.2 mm outside a side face"] = {"largest_B_T": v, "at_mm": w}
Aout["bare_magnet"] = bare
Aout["basis"] = {"plate_field_on_skin_plane_max_T": 0.229, "bare_pole_face_T": 0.97}
res["A_surfaces"] = Aout
print("A skin plane %.1f mT at %s; pole face %s" % (skin * 1e3, where, {k: round(v["largest_B_T"], 3) for k, v in bare.items() if isinstance(v, dict)}))

# ------------------------------------------------------------------ B wall thickness for 400 mT
LIM = 0.400


def wall_for(face, level=LIM):
    """Smallest distance from the named magnet face at which the plane parallel to it stays below the level."""
    def fmax(t):
        # the largest values lie over the pole edges, so one quadrant is enough (the field magnitude is symmetric)
        if face == "pole end":
            return refine_max(0, HX + t, (0.0, HY + 8 * mm), (Z_MID, Z_MID + 14 * mm))
        if face == "side":
            return refine_max(1, HY + t, (0.0, HX + 8 * mm), (Z_MID, Z_MID + 14 * mm))
        return refine_max(2, Z_BACK - t, (0.0, HX + 8 * mm), (0.0, HY + 8 * mm))          # back; the front is the same by symmetry
    return brentq(lambda t: fmax(t) - level, 0.3 * mm, 20 * mm, xtol=2e-6) / mm, {f"{t} mm": fmax(t * mm) * 1e3 for t in (2.6, 3.0, 5.0)}


Bout = {}
for face in ("pole end", "side", "back"):
    t400, at = wall_for(face)
    t400_hi, _ = wall_for(face, LIM * 1.45 / 1.48)          # cubes at the upper end of the N52 remanence range, 1.48 T
    Bout[face] = {"wall_for_400_mT_mm": t400, "wall_for_400_mT_with_Br_1p48_T_mm": t400_hi, "largest_B_mT_at": at}
    print("B", face, "wall for 400 mT %.2f mm (%.2f mm with Br 1.48 T)" % (t400, t400_hi), {k: round(v, 1) for k, v in at.items()}, flush=True)


def box_surface_max(tx, ty, tz_back, z_front=0.0):
    """Largest |B| on each face of the outer box of a housing: x = +-(HX + tx), y = +-(HY + ty), z from Z_BACK - tz_back to z_front."""
    x1, y1, z0, z1 = HX + tx, HY + ty, Z_BACK - tz_back, z_front
    out = {}
    for name, args in (("pole end", (0, x1, (0.0, y1), (z0, z1))), ("side", (1, y1, (0.0, x1), (z0, z1))),
                       ("back", (2, z0, (0.0, x1), (0.0, y1))), ("front (skin plane)", (2, z1, (0.0, x1), (0.0, y1)))):
        v, w = refine_max(*args, coarse=0.25 * mm, fine=0.02 * mm, where=True)
        out[name] = {"largest_B_mT": v * 1e3, "at_mm": w}
    return out


Bout["box_with_the_walls_of_REQ_SAF_003"] = box_surface_max(5.0 * mm, 2.6 * mm, 2.6 * mm)
Bout["housing_as_drawn_126_x_118_x_38_mm"] = box_surface_max((126.0 / 2) * mm - HX, (118.0 / 2) * mm - HY, 38.0 * mm - 7.0 * mm - A)
Bout["basis"] = {"safe_wall_pole_end_min_m": 0.005, "safe_wall_other_faces_min_m": 0.0026, "chief_mm": [4.99, 2.59]}
res["B_walls"] = Bout
print("B box with the required walls:", {k: round(v["largest_B_mT"], 1) for k, v in Bout["box_with_the_walls_of_REQ_SAF_003"].items()})
print("B housing as drawn:", {k: round(v["largest_B_mT"], 1) for k, v in Bout["housing_as_drawn_126_x_118_x_38_mm"].items()})

# ------------------------------------------------------------------ C contours
centre = np.array([0.0, 0.0, Z_MID])


def contour(direction, level):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    f = lambda r: float(bmag(centre + r * d)[0]) - level
    return brentq(f, 0.08, 3.0, xtol=1e-7)


Cout = {}
for level in (0.5e-3, 1e-3, 3e-3):
    Cout[f"{level * 1e3:g} mT"] = {"along_b0_m": contour((1, 0, 0), level), "across_m": contour((0, 1, 0), level), "normal_m": contour((0, 0, 1), level)}
# worst direction on a Fibonacci sphere
k = np.arange(2000) + 0.5
phi = np.arccos(1 - 2 * k / 2000)
th = math.pi * (1 + 5**0.5) * k
dirs = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], axis=1)
r_test = Cout["0.5 mT"]["along_b0_m"]
vals = bmag(centre + r_test * dirs)
Cout["0.5 mT"]["largest_field_on_the_sphere_through_the_along_b0_point_mT"] = float(vals.max() * 1e3)
m = b.dipole_moment(C, (A,) * 3, J)
Cout["dipole_moment_Am2"] = m
Cout["point_dipole_estimate_0p5mT_m"] = {"along": (MU0 * m / (2 * math.pi * 0.5e-3)) ** (1 / 3), "across": (MU0 * m / (4 * math.pi * 0.5e-3)) ** (1 / 3)}
Cout["skin_plane_distance_of_0p5mT_along_b0_from_the_head_end_m"] = Cout["0.5 mT"]["along_b0_m"] - 0.063
Cout["earth_field_effect"] = "a 50 uT ambient field changes the measured 0.5 mT distance by about +-3 % (r ~ B^(-1/3))"
Cout["basis"] = {"plate_stray_0p5mT_distance_m": [0.395, 0.313, 0.306], "REQ-PLT-010": [0.40, 0.32]}
res["C_contours"] = Cout
print("C", {k: {a: round(v, 4) for a, v in d.items() if isinstance(v, float)} for k, d in Cout.items() if isinstance(d, dict) and "along_b0_m" in d}, "moment %.2f" % m)

# ------------------------------------------------------------------ D pull on soft steel against its weight
MS, RHO_FE, G0 = 1.7e6, 7850.0, 9.81


def pull_over_weight(p, n_demag):
    p = np.asarray(p, float)
    h = 1e-4
    b0 = float(bmag(p)[0])
    grad = np.array([(float(bmag(p + h * e)[0]) - float(bmag(p - h * e)[0])) / (2 * h) for e in np.eye(3)])
    mag = min(b0 / (MU0 * n_demag), MS)
    return mag * float(np.linalg.norm(grad)) / (RHO_FE * G0)


Dout = {}
for label, nd in (("ball (N = 1/3)", 1 / 3), ("object 5:1 (N = 0.056)", 0.0558), ("needle or paper clip 20:1 (N = 0.0068)", 0.0068)):
    row = {}
    for name, d, r0 in (("along_b0", (1, 0, 0), HX + 3 * mm), ("across", (0, 1, 0), HY + 3 * mm), ("normal", (0, 0, 1), A / 2 + 3 * mm)):
        d = np.array(d, float)
        f = lambda r: pull_over_weight(centre + r * d, nd) - 1.0
        # outermost crossing; None if the pull is below the weight everywhere beyond 3 mm from the magnet
        rr = np.geomspace(r0, 1.0, 80)
        ff = np.array([f(r) for r in rr])
        cross = [i for i in range(len(rr) - 1) if ff[i] > 0 >= ff[i + 1]]
        row[f"pull_equals_weight_{name}_m"] = brentq(f, rr[cross[-1]], rr[cross[-1] + 1], xtol=1e-6) if cross else None
    row["pull_over_weight_at_0.10_m_along_b0"] = pull_over_weight(centre + np.array([0.10, 0, 0]), nd)
    Dout[label] = row
Dout["basis"] = "risk R18: a needle is pulled with more than its weight inside about 0.17 m (E, scaled from 0.157 m of the 48-cube plate)"
Dout["model"] = "magnetisation B / (mu0 N) up to 1.7 MA/m, force M grad|B| per volume against rho g (E; the criterion of the deflection test)"
res["D_projectile"] = Dout
print("D", {k: {a: (round(v, 3) if v is not None else None) for a, v in d.items()} for k, d in Dout.items() if isinstance(d, dict)})

# ------------------------------------------------------------------ E limits read in ICNIRP 2009
res["E_limits_ICNIRP_2009"] = {
    "source": "ICNIRP, Guidelines on limits of exposure to static magnetic fields, Health Phys. 96(4):504-514 (2009); PDF opened and read by me",
    "url": "https://www.icnirp.org/cms/upload/publications/ICNIRPstatgdl.pdf",
    "table_2": {"occupational, head and trunk, T": 2.0, "occupational, limbs, T": 8.0, "general public, any part of the body, T": 0.4},
    "notes_read": [
        "the limits are to be viewed as spatial peak values (Table 2, note a)",
        "occupational exposure up to 8 T is allowed in a controlled environment (note b)",
        "0.5 mT is not an ICNIRP limit: the text says that practical policies for implanted electronic devices, ferromagnetic implants and "
        "flying objects can lead to much lower restriction levels such as 0.5 mT, citing IEC 2002",
        "devices are in general not adversely affected below 0.5 mT; flying-object risk arises at several millitesla",
        "the guideline does not apply to patients undergoing medical diagnosis or treatment (scope)"],
    "use_in_the_basis": "400 mT at any accessible surface (REQ-SAF-003) is the general-public value; the operator's hand would be allowed 8 T and the "
                        "trunk 2 T, so 400 mT is the conservative choice.  The 0.5 mT line of REQ-PLT-010 / REQ-SAF-009 is the IEC-derived practice "
                        "the guideline refers to, not a limit it sets."}

res["runtime_s"] = time.time() - t0
b.dump(HERE / "results.json", res)
print("done in %.1f s" % res["runtime_s"])
