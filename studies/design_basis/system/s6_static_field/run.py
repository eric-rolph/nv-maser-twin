"""System study 6 - static-field safety and magnet assembly forces (magpylib).

Magnets
  PLATE  imaging magnet of the imaging memo: 48 N52 cubes of 12.7 mm, 6 along x (the magnetisation and B0
         direction) x 8 along y x 1 deep, front face 6.0 mm behind the skin plane z = 0 (tissue at z > 0)
  XA     maser magnet of the magnet memo, built from its block list (blocks_XA.csv, read only)

Sections
  V  validation of the force calculation: far-field dipole formula; an independent energy-gradient
     calculation; the vendor's measured pull force of one cube on a steel plate; the magnet memo's forces
  F  field checks against the imaging memo (B0 and gradient on the axis, dipole moment)
  E  exposure: largest field on the housing surface, contours at 0.5, 1, 3 and 40 mT
  P  projectile risk: distance at which the pull on a steel object exceeds its weight
  S  pull of the head towards a steel surface (image method) and torque and force in a scanner field
  A  assembly of the plate: loads on every cube when complete; insertion forces cube by cube
  X  assembly of XA: insertion force of a bar; force between the half-stacks against their gap
  B  stray field of the head at the base unit and at the maser module, against distance
Run:  python studies/design_basis/system/s6_static_field/run.py        (about 60 s on one thread)
Writes results.json, fig_contours.png, fig_assembly.png, fig_projectile.png.
"""
from __future__ import annotations

import csv
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import magpylib as magpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from syslib import write_json  # noqa: E402

t_start = time.time()
MU0 = 4e-7 * math.pi
res: dict = {"script": "studies/design_basis/system/s6_static_field/run.py"}
BR_N52 = 1.45            # T, value used by the imaging memo (vendor range 1.42-1.48, L there)
CUBE = 12.7e-3
RHO_NDFEB = 7500.0
STANDOFF = 6.0e-3        # skin to magnet face (imaging memo)
G0 = 9.81


def cube(pos, pol=(BR_N52, 0, 0), a=CUBE):
    return magpy.magnet.Cuboid(polarization=pol, dimension=(a, a, a), position=pos)


def plate(nx=6, ny=8, pitch=CUBE, standoff=STANDOFF, br=BR_N52):
    parts = []
    for i in range(nx):
        for j in range(ny):
            parts.append(cube(((i - (nx - 1) / 2) * pitch, (j - (ny - 1) / 2) * pitch, -standoff - CUBE / 2), (br, 0, 0)))
    return parts


def ft(sources, target, meshing=(4, 4, 4)):
    f, t = magpy.getFT(sources, target, meshing=meshing)
    return np.asarray(f).reshape(-1, 3).sum(axis=0), np.asarray(t).reshape(-1, 3).sum(axis=0)


def bmag(col, pts):
    return np.linalg.norm(np.atleast_2d(col.getB(np.atleast_2d(pts))), axis=1)


def grad_bmag(col, p, h=1e-4):
    p = np.asarray(p, float)
    g = np.zeros(3)
    for k in range(3):
        d = np.zeros(3)
        d[k] = h
        g[k] = (bmag(col, p + d)[0] - bmag(col, p - d)[0]) / (2 * h)
    return g


# ------------------------------------------------------------------ V validation of forces
V = []
m_cube = BR_N52 * CUBE**3 / MU0
c1, c2 = cube((0, 0, 0)), cube((20 * CUBE, 0, 0))
f, _ = ft([c1], c2, meshing=(4, 4, 4))
f_dip = -3 * MU0 * m_cube**2 / (2 * math.pi * (20 * CUBE) ** 4)
V.append({"check": "two coaxial cubes 20 edge lengths apart against the point-dipole force", "model_N": float(f[0]), "exact_N": f_dip})

# independent energy gradient: U = -integral M.B dV over the target with Gauss points, F = -dU/dx
gx, gw = np.polynomial.legendre.leggauss(8)
pts = np.array([[a, b, c] for a in gx for b in gx for c in gx]) * CUBE / 2
wts = np.array([a * b * c for a in gw for b in gw for c in gw]) * (CUBE / 2) ** 3


def energy(src, centre, mvec):
    b = src.getB(pts + np.asarray(centre))
    return -float(wts @ (b @ mvec))


sep = CUBE + 1.0e-3
src = cube((0, 0, 0))
mvec = np.array([BR_N52 / MU0, 0, 0])
h = 2e-6
f_en = -(energy(src, (sep + h, 0, 0), mvec) - energy(src, (sep - h, 0, 0), mvec)) / (2 * h)
f_mp, _ = ft([src], cube((sep, 0, 0)), meshing=(6, 6, 6))
V.append({"check": "two cubes head to tail, 1 mm apart: getFT against the energy gradient", "model_N": float(f_mp[0]), "exact_N": f_en})
conv = {}
for n in (2, 3, 4, 6, 8):
    conv[n] = float(ft([src], cube((sep, 0, 0)), meshing=(n, n, n))[0][0])
res["V_meshing_convergence_N"] = conv

# vendor pull force of one cube on a thick steel plate (K&J B888-N52, L): 23.16 lb = 103.0 N.
# Image method: a cube magnetised along the plate normal sees its mirror image with the same magnetisation.
pull = {}
for br in (1.45, 1.48):
    for gap_um in (0.0, 20.0, 50.0):
        g = gap_um * 1e-6
        a = cube((0, 0, CUBE / 2 + g), (0, 0, br))
        b = cube((0, 0, -CUBE / 2 - g), (0, 0, br))
        pull[f"Br {br} T, coating gap {gap_um:.0f} um"] = float(-ft([b], a, meshing=(8, 8, 8))[0][2])
res["V_pull_force_cube_on_steel_N"] = {"model": pull, "vendor_case1_N": 23.16 * 4.44822}
V.append({"check": "pull of one cube on steel, Br 1.45 T, 20 um coating gap, against the vendor value", "model_N": pull["Br 1.45 T, coating gap 20 um"],
          "exact_N": 23.16 * 4.44822})
for v in V:
    v["rel_error"] = v["model_N"] / v["exact_N"] - 1
    print(f"V {v['check']:82s} {v['model_N']:+.5g} vs {v['exact_N']:+.5g}  {v['rel_error']:+.1e}", flush=True)
res["V_validation"] = V

# ------------------------------------------------------------------ F field checks of the plate
cubes = plate()
P = magpy.Collection(*cubes)
mom = len(cubes) * m_cube
F = {"mass_kg": len(cubes) * CUBE**3 * RHO_NDFEB, "mass_kg_vendor_cube_15p37g": len(cubes) * 15.37e-3, "dipole_moment_Am2": mom,
     "on_axis": {}}
for d_mm, b_ref, g_ref in ((5, 98, 2.3), (10, 86, 2.35), (15, 75, 2.25), (20, 64, 2.05)):
    p = np.array([0, 0, d_mm * 1e-3])
    F["on_axis"][f"{d_mm} mm"] = {"B_mT": float(bmag(P, p)[0] * 1e3), "imaging_memo_mT": b_ref,
                                  "gradient_T_per_m": float(-grad_bmag(P, p)[2]), "imaging_memo_T_per_m": g_ref}
res["F_plate_field"] = F
print("F", {k: (round(v["B_mT"], 1), round(v["gradient_T_per_m"], 2)) for k, v in F["on_axis"].items()}, "moment", round(mom, 1))
# insulation between the cubes (IMG-008): pitch 12.8 or 12.9 mm instead of 12.7
F["pitch_sensitivity"] = {}
for pitch in (12.7e-3, 12.8e-3, 12.9e-3):
    Pp = magpy.Collection(*plate(pitch=pitch))
    F["pitch_sensitivity"][f"{pitch * 1e3:.1f} mm"] = {f"{d} mm": float(bmag(Pp, (0, 0, d * 1e-3))[0] * 1e3) for d in (5, 10, 15, 20)}

# ------------------------------------------------------------------ E exposure and contours
centre = np.array([0, 0, -STANDOFF - CUBE / 2])


def contour_distance(col, direction, level, r_lo=0.02, r_hi=5.0, origin=centre):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    fn = lambda r: bmag(col, origin + r * d)[0] - level
    return brentq(fn, r_lo, r_hi)


E = {"contours_m_from_magnet_centre": {}}
dirs = {"along +x (B0, magnetisation)": (1, 0, 0), "along +y": (0, 1, 0), "along +z (into the patient)": (0, 0, 1), "along -z (behind the head)": (0, 0, -1),
        "diagonal xz": (1, 0, 1)}
for lev_name, lev in (("0.5 mT", 0.5e-3), ("1 mT", 1e-3), ("3 mT", 3e-3), ("40 mT", 40e-3)):
    E["contours_m_from_magnet_centre"][lev_name] = {k: contour_distance(P, v, lev, r_lo=0.045 if lev < 0.03 else 0.03) for k, v in dirs.items()}
E["dipole_estimate_0p5mT_axial_m"] = (MU0 * mom / (2 * math.pi * 0.5e-3)) ** (1 / 3)
E["dipole_estimate_0p5mT_equatorial_m"] = (MU0 * mom / (4 * math.pi * 0.5e-3)) ** (1 / 3)
# largest field on the skin plane and on a housing 3 mm outside the magnet on the other faces
xs = np.linspace(-60e-3, 60e-3, 121)
ys = np.linspace(-70e-3, 70e-3, 141)
X, Y = np.meshgrid(xs, ys, indexing="ij")
skin = bmag(P, np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)]))
E["max_B_on_skin_plane_mT"] = float(skin.max() * 1e3)
hx, hy = 3 * CUBE + 3e-3, 4 * CUBE + 3e-3
zz = np.linspace(-STANDOFF - CUBE - 3e-3, 0, 25)
Yg, Zg = np.meshgrid(ys, zz, indexing="ij")
pole_face = bmag(P, np.column_stack([np.full(Yg.size, hx), Yg.ravel(), Zg.ravel()]))
E["max_B_on_housing_pole_end_3mm_wall_mT"] = float(pole_face.max() * 1e3)
back = bmag(P, np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, -STANDOFF - CUBE - 3e-3)]))
E["max_B_on_housing_back_3mm_wall_mT"] = float(back.max() * 1e3)
bare = bmag(P, np.column_stack([np.full(Yg.size, 3 * CUBE + 0.2e-3), Yg.ravel(), Zg.ravel()]))
E["max_B_at_bare_pole_face_mT"] = float(bare.max() * 1e3)
def worst_on_plane(axis, coord):
    """Largest |B| on a plane parallel to a magnet face (axis 0: pole end, 2: back)."""
    if axis == 0:
        pts_ = np.column_stack([np.full(Yg.size, coord), Yg.ravel(), Zg.ravel()])
    else:
        pts_ = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, coord)])
    return float(bmag(P, pts_).max())


E["wall_for_field_limit_mm"] = {}
for lim in (0.4, 0.2):
    E["wall_for_field_limit_mm"][f"pole end, {lim * 1e3:.0f} mT"] = 1e3 * (brentq(lambda w: worst_on_plane(0, 3 * CUBE + w) - lim, 0.2e-3, 60e-3))
    E["wall_for_field_limit_mm"][f"back, {lim * 1e3:.0f} mT"] = 1e3 * (brentq(lambda w: worst_on_plane(2, -STANDOFF - CUBE - w) - lim, 0.2e-3, 60e-3))
    E["wall_for_field_limit_mm"][f"front (skin side), {lim * 1e3:.0f} mT"] = 1e3 * (brentq(lambda w: worst_on_plane(2, -STANDOFF + w) - lim, 0.2e-3, 60e-3))
E["limits_mT"] = {"ICNIRP 2009 general public, any part of the body": 400, "ICNIRP 2009 occupational, head and trunk": 2000,
                  "ICNIRP 2009 occupational, limbs": 8000, "implanted electronic devices and ferromagnetic implants": 0.5}
res["E_exposure"] = E
print("E 0.5 mT:", {k: round(v, 3) for k, v in E["contours_m_from_magnet_centre"]["0.5 mT"].items()})
print("E max on skin plane", round(E["max_B_on_skin_plane_mT"], 1), "mT; pole-end housing", round(E["max_B_on_housing_pole_end_3mm_wall_mT"], 1),
      "; back", round(E["max_B_on_housing_back_3mm_wall_mT"], 1), "; bare pole face", round(E["max_B_at_bare_pole_face_mT"], 1))

# ------------------------------------------------------------------ P projectile
MS_STEEL, RHO_STEEL = 1.7e6, 7850.0


def pull_over_weight(col, p, n_demag):
    b = bmag(col, p)[0]
    g = np.linalg.norm(grad_bmag(col, p, 5e-4))
    m = min(b / (MU0 * n_demag), MS_STEEL)
    return m * g / (RHO_STEEL * G0)


Pj = {}
for shape, n_d in (("steel ball (N = 1/3)", 1 / 3), ("elongated object, 5:1 (N = 0.056)", 0.0558), ("needle or paper clip, 20:1 (N = 0.0068)", 0.0068)):
    Pj[shape] = {}
    for k, v in dirs.items():
        d = np.asarray(v, float) / np.linalg.norm(v)
        fn = lambda r: pull_over_weight(P, centre + r * d, n_d) - 1.0
        try:
            Pj[shape][k] = brentq(fn, 0.05, 3.0)
        except ValueError:
            Pj[shape][k] = float("nan")
    # acceleration ratio at the skin-side face and at 0.1 m
    Pj[shape]["pull_over_weight_at_0.10_m_along_x"] = pull_over_weight(P, centre + np.array([0.10, 0, 0]), n_d)
    print("P", shape, {k: round(v, 3) for k, v in Pj[shape].items()})
Pj["note"] = ("soft steel, magnetisation B/(mu0 N) up to saturation 1.7 MA/m; pull = M grad|B| against weight rho g; "
              "the distance is from the magnet centre; ASTM F2052 uses the same criterion (deflection 45 degrees)")
res["P_projectile"] = Pj

# ------------------------------------------------------------------ S steel surface, scanner field
def image_force(parts, plane_axis, plane_pos):
    """Force on the magnet from a mu -> infinity half space whose surface is the plane axis = plane_pos."""
    imgs = []
    for c in parts:
        pos = np.array(c.position, float)
        pol = np.array(c.polarization, float)
        pos_i = pos.copy()
        pos_i[plane_axis] = 2 * plane_pos - pos[plane_axis]
        pol_i = -pol
        pol_i[plane_axis] = pol[plane_axis]            # normal component keeps its sign, tangential flips
        imgs.append(magpy.magnet.Cuboid(polarization=tuple(pol_i), dimension=c.dimension, position=tuple(pos_i)))
    tgt = magpy.Collection(*[magpy.magnet.Cuboid(polarization=c.polarization, dimension=c.dimension, position=c.position) for c in parts])
    f, t = magpy.getFT(imgs, tgt, meshing=(3, 3, 3))
    return np.asarray(f).reshape(-1, 3).sum(axis=0)


S = {"front_face_towards_steel": {}, "pole_end_towards_steel": {}, "back_towards_steel": {}}
for gap_mm in (0.5, 2.0, 6.0, 7.0, 10.0, 20.0, 30.0, 40.0, 50.0):
    S["front_face_towards_steel"][f"{gap_mm} mm from the magnet face"] = float(image_force(cubes, 2, -STANDOFF + gap_mm * 1e-3)[2])
    S["pole_end_towards_steel"][f"{gap_mm} mm from the pole face"] = float(image_force(cubes, 0, 3 * CUBE + gap_mm * 1e-3)[0])
S["note"] = "positive = towards the steel; 6 to 7 mm is the closed head lying face down on a steel table"
S["torque_in_scanner_Nm"] = {"1.5 T": mom * 1.5, "3 T": mom * 3.0}
S["force_in_scanner_fringe_N"] = {"gradient 3 T/m": mom * 3.0, "gradient 8 T/m": mom * 8.0}
S["torque_in_earth_field_Nm"] = mom * 50e-6
S["weight_N"] = F["mass_kg"] * G0
res["S_steel_and_scanner"] = S
print("S front:", {k: round(v, 1) for k, v in S["front_face_towards_steel"].items()})
print("S pole end:", {k: round(v, 1) for k, v in S["pole_end_towards_steel"].items()})

# ------------------------------------------------------------------ A assembly of the plate
A = {}
nx, ny = 6, 8
fl = []
for i, c in enumerate(cubes):
    others = [o for j, o in enumerate(cubes) if j != i]
    f, t = ft(others, c, meshing=(4, 4, 4))
    fl.append((f, t))
fa = np.array([f for f, t in fl])
ta = np.array([t for f, t in fl])
A["complete_array"] = {"largest_force_N": float(np.linalg.norm(fa, axis=1).max()), "largest_Fx_N": float(np.abs(fa[:, 0]).max()),
                       "largest_Fy_N": float(np.abs(fa[:, 1]).max()), "largest_Fz_N": float(np.abs(fa[:, 2]).max()),
                       "largest_torque_Nm": float(np.linalg.norm(ta, axis=1).max()),
                       "sum_of_forces_N": fa.sum(axis=0).tolist(), "cube_weight_N": CUBE**3 * RHO_NDFEB * G0}
# a whole row (6 cubes head to tail along x) against the other rows
rows = [[cubes[i * ny + j] for i in range(nx)] for j in range(ny)]
row_f = []
for j in range(ny):
    others = [c for jj in range(ny) if jj != j for c in rows[jj]]
    f, t = magpy.getFT(others, magpy.Collection(*[magpy.magnet.Cuboid(polarization=c.polarization, dimension=c.dimension, position=c.position) for c in rows[j]]),
                       meshing=(3, 3, 3))
    row_f.append(np.asarray(f).reshape(-1, 3).sum(axis=0))
row_f = np.array(row_f)
A["rows"] = {"force_on_each_row_y_N": row_f[:, 1].tolist(), "largest_row_force_N": float(np.linalg.norm(row_f, axis=1).max())}
# pressing a complete row (pre-assembled chain of 6) into the tray along +z, rows from the centre outwards
row_ins = dict(push=0.0, pull_in=0.0, lateral=0.0, torque=0.0)
placed_rows = []
for j in (3, 4, 2, 5, 1, 6, 0, 7):
    if placed_rows:
        src_ = [c for jj in placed_rows for c in rows[jj]]
        for hgt in (40, 30, 20, 15, 12, 9, 6, 4, 2, 1, 0.0):
            tgt_ = magpy.Collection(*[magpy.magnet.Cuboid(polarization=c.polarization, dimension=c.dimension,
                                                          position=tuple(np.array(c.position) - np.array([0, 0, hgt * 1e-3]))) for c in rows[j]])
            f_, t_ = magpy.getFT(src_, tgt_, meshing=(3, 3, 3))
            f_, t_ = np.asarray(f_).reshape(-1, 3).sum(axis=0), np.asarray(t_).reshape(-1, 3).sum(axis=0)
            row_ins["push"] = max(row_ins["push"], float(-f_[2]))
            row_ins["pull_in"] = max(row_ins["pull_in"], float(f_[2]))
            row_ins["lateral"] = max(row_ins["lateral"], float(np.hypot(f_[0], f_[1])))
            row_ins["torque"] = max(row_ins["torque"], float(np.linalg.norm(t_)))
    placed_rows.append(j)
A["row_insertion_centre_outwards"] = row_ins
print("A row insertion", {k: round(v, 2) for k, v in row_ins.items()})
# head-to-tail attraction inside a row: pull needed to take the end cube off a row of 6, and two cubes apart
A["end_cube_off_a_row_N"] = float(abs(ft(rows[0][:5], cube(tuple(np.array(rows[0][5].position) + np.array([0.05e-3, 0, 0]))))[0][0]))
# insertion cube by cube, along -z from behind the frame (the frame's back is open, the skin side closed), order: row by row
heights = np.array([40, 30, 20, 15, 12, 9, 6, 4, 2, 1, 0.0]) * 1e-3
orders = {
    "row by row (each row along x from one end), rows from one edge to the other": [(i, j) for j in range(ny) for i in range(nx)],
    "row by row, rows from the centre outwards": [(i, j) for j in (3, 4, 2, 5, 1, 6, 0, 7) for i in range(nx)],
    "column by column (across y), columns from one pole end to the other": [(i, j) for i in range(nx) for j in range(ny)],
}
for oname, order in orders.items():
    placed, worst = [], dict(push=0.0, snap=0.0, lateral=0.0, torque=0.0)
    per_cube = []
    for (i, j) in order:
        c0 = cubes[i * ny + j]
        rec = dict(push=0.0, snap=0.0, lateral=0.0, torque=0.0)
        if placed:
            for hgt in heights:
                # the cube travels towards +z (from behind the head towards the skin side floor of its pocket)
                cm = cube(tuple(np.array(c0.position) - np.array([0, 0, hgt])))
                f, t = ft(placed, cm, meshing=(3, 3, 3))
                rec["push"] = max(rec["push"], -f[2])          # force opposing the insertion (pointing back out, -z)
                rec["snap"] = max(rec["snap"], f[2])           # force pulling the cube in
                rec["lateral"] = max(rec["lateral"], float(np.hypot(f[0], f[1])))
                rec["torque"] = max(rec["torque"], float(np.linalg.norm(t)))
        per_cube.append(rec)
        for k in worst:
            worst[k] = max(worst[k], rec[k])
        placed.append(c0)
    A[f"insertion: {oname}"] = {"largest_push_N": worst["push"], "largest_pull_in_N": worst["snap"], "largest_lateral_N": worst["lateral"],
                                "largest_torque_Nm": worst["torque"],
                                "push_per_cube_N": [r["push"] for r in per_cube], "lateral_per_cube_N": [r["lateral"] for r in per_cube]}
    print("A insertion", oname[:40], {k: round(v, 2) for k, v in A[f"insertion: {oname}"].items() if not isinstance(v, list)}, flush=True)
A["free_cube_torque_Nm_at_90_deg_in_0p3_T"] = m_cube * 0.3
res["A_plate_assembly"] = A
print("A complete:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in A["complete_array"].items() if k != "sum_of_forces_N"})
print("A rows Fy:", np.round(row_f[:, 1], 1).tolist())

# ------------------------------------------------------------------ X maser magnet XA
BR_SMCO_EFF = 1.105 * 0.9745          # magnet memo: mid-band remanence times the permeability factor
blk = list(csv.DictReader(open(HERE.parent.parent / "maser_magnet" / "s2_halbach_designs" / "blocks_XA.csv")))


def xa_bar(b, dz=0.0, br=BR_SMCO_EFF):
    a, L = float(b["bar_a_mm"]) * 1e-3, float(b["bar_length_mm"]) * 1e-3
    th = float(b["pocket_and_magnetisation_angle_deg"])
    m = magpy.magnet.Cuboid(polarization=(br, 0, 0), dimension=(a, a, L))
    m.rotate_from_angax(th, "z")
    m.position = (float(b["x_mm"]) * 1e-3, float(b["y_mm"]) * 1e-3, float(b["z_centre_mm"]) * 1e-3 + dz)
    return m


bars = [xa_bar(b) for b in blk]
XAc = magpy.Collection(*bars)
b_centre = XAc.getB((0, 0, 0))
Xr = {"B_centre_mT": float(np.linalg.norm(b_centre) * 1e3), "magnet_memo_mT": 452.11, "n_bars": len(bars),
      "mass_kg": len(bars) * 7e-3 * 7e-3 * 36e-3 * 8300}
top = [i for i, b in enumerate(blk) if float(b["z_centre_mm"]) > 0]
bot = [i for i in range(len(blk)) if i not in top]
# complete magnet: force and torque on every bar of the top half
fmax, tmax = 0.0, 0.0
for i in top:
    f, t = ft([bars[j] for j in range(len(bars)) if j != i], bars[i], meshing=(3, 3, 8))
    fmax, tmax = max(fmax, float(np.linalg.norm(f))), max(tmax, float(abs(t[2])))
Xr["largest_force_on_a_bar_N"] = fmax
Xr["largest_axial_torque_on_a_bar_Nm"] = tmax
Xr["magnet_memo_values"] = {"force_N": 28.0, "torque_Nm": 0.27, "half_stack_repulsion_N": 219.0}
# half-stack mating: force on the top half against the axial gap
mate = {}
z0 = float(blk[top[0]]["z_centre_mm"]) * 1e-3 - 18e-3          # half of the nominal gap
for gap_mm in (0.479, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0):
    dz = (gap_mm * 1e-3) / 2 - z0
    tb = [xa_bar(blk[i], dz) for i in top]
    bb = [xa_bar(blk[i], -dz) for i in bot]
    f, t = magpy.getFT(bb, magpy.Collection(*tb), meshing=(2, 2, 6))
    mate[f"{gap_mm} mm"] = float(np.asarray(f).reshape(-1, 3).sum(axis=0)[2])
Xr["half_stack_force_vs_gap_N"] = mate
_g = np.array([float(k.split()[0]) for k in mate]) * 1e-3
Xr["half_stack_closing_work_J"] = float(np.trapezoid(np.array(list(mate.values())), _g))
# insertion of the last bar of the top half-stack along -z (from the outer end), others of that half in place,
# bottom half absent (half-stacks are built separately); worst bar of each layer
ins = {}
for layer in ("layer1/top", "layer2/top"):
    ids = [i for i in top if blk[i]["tag"] == layer]
    worst = dict(push=0.0, pull=0.0, lateral=0.0, torque=0.0)
    for i in ids[:4]:                                           # symmetry: a quarter of the ring is enough
        others = [bars[j] for j in top if j != i]
        for out_mm in (40, 36, 30, 24, 18, 12, 6, 3, 0):
            bm = xa_bar(blk[i], out_mm * 1e-3)
            f, t = ft(others, bm, meshing=(3, 3, 8))
            worst["push"] = max(worst["push"], float(f[2]))        # +z = back out of the pocket
            worst["pull"] = max(worst["pull"], float(-f[2]))
            worst["lateral"] = max(worst["lateral"], float(np.hypot(f[0], f[1])))
            worst["torque"] = max(worst["torque"], float(np.linalg.norm(t)))
    ins[layer] = worst
Xr["bar_insertion_into_a_half_stack"] = ins
Xr["bending_stress_MPa_bar_under_largest_force"] = 3 * fmax * 0.036 / (2 * 0.007 * 0.007**2) / 1e6
Xr["flexural_strength_MPa_recoma"] = 120.0
res["X_maser_magnet"] = Xr
print("X", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in Xr.items()}, flush=True)

# ------------------------------------------------------------------ B stray field of the head at the base unit
Bs = {}
for d in (0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
    vals = {}
    for k, v in (("x", (1, 0, 0)), ("y", (0, 1, 0)), ("z", (0, 0, -1))):
        p = centre + d * np.array(v, float)
        b = bmag(P, p)[0]
        g = np.linalg.norm(grad_bmag(P, p, 2e-3))
        vals[k] = {"B_uT": b * 1e6, "gradient_mT_per_m": g * 1e3, "rms_over_2mm_diamond_uT": g * 2e-3 / math.sqrt(12) * 1e6}
    worst_b = max(v["B_uT"] for v in vals.values())
    Bs[f"{d} m"] = {"by_direction": vals, "largest_B_uT": worst_b, "swing_if_head_reversed_uT": 2 * worst_b,
                    "swing_inside_steel_can_factor_30_uT": 2 * worst_b / 30}
res["B_stray_at_base"] = Bs
# distance at which reversing the head changes the field by a given amount: on the dipole axis B = mu0 m / (2 pi d^3),
# the swing on reversal is 2 B = mu0 m / (pi d^3)
def swing_distance(swing_t, shield=1.0):
    return float((MU0 * mom / (math.pi * swing_t * shield)) ** (1 / 3))


res["B_distance_for_swing_2p3uT_no_can_m"] = swing_distance(2.3e-6)
res["B_distance_for_swing_2p3uT_with_can_m"] = swing_distance(2.3e-6, 30.0)
res["B_distance_for_swing_11uT_with_can_m"] = swing_distance(11e-6, 30.0)
res["B_distance_check"] = {"swing_at_1m_from_the_closed_form_uT": MU0 * mom / math.pi * 1e6,
                           "swing_at_1m_from_the_magnet_model_uT": Bs["1.0 m"]["swing_if_head_reversed_uT"],
                           "magnet_memo_MM22_m": {"with_can": 1.0, "without_can": 3.0, "moment_used_there_Am2": 146.0},
                           "same_criterion_for_146_Am2_m": {"with_can": float((MU0 * 146.0 / (math.pi * 2.3e-6 * 30.0)) ** (1 / 3)),
                                                            "without_can": float((MU0 * 146.0 / (math.pi * 2.3e-6)) ** (1 / 3))}}
# the head in the Earth's field, were the maser inside it: change of the field component along B0 on reorientation
res["B_earth_field_swing_on_reorientation_uT"] = {"Earth field uT": 50.0, "swing_uT": 100.0, "drift_budget_uT": 2.3, "lock_capture_range_uT": 11.0}
print("B", {k: (round(v["largest_B_uT"], 2), round(v["swing_inside_steel_can_factor_30_uT"], 3)) for k, v in Bs.items()})
# imaging-magnet field at the old maser bay positions (maser inside the head), for the plate
bay = {}
for back_mm in (72, 83, 106):
    p = np.array([0, 0, -back_mm * 1e-3])
    g = np.linalg.norm(grad_bmag(P, p, 5e-4))
    bay[f"{back_mm} mm behind the face plane"] = {"B_mT": float(bmag(P, p)[0] * 1e3), "gradient_T_per_m": float(g),
                                                 "rms_over_2mm_uT": float(g * 2e-3 / math.sqrt(12) * 1e6)}
res["B_plate_field_at_old_maser_bay"] = bay
print("bay", {k: (round(v["B_mT"], 2), round(v["gradient_T_per_m"], 3), round(v["rms_over_2mm_uT"], 1)) for k, v in bay.items()})

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
g = np.linspace(-0.5, 0.5, 161)
Xg, Zg = np.meshgrid(g, g, indexing="ij")
Bxz = bmag(P, np.column_stack([Xg.ravel(), np.zeros(Xg.size), Zg.ravel() + centre[2]])).reshape(Xg.shape)
cs = ax[0].contour(Xg, Zg, Bxz * 1e3, levels=[0.5, 1, 3, 40], colors=["C3", "C1", "C0", "k"])
ax[0].clabel(cs, fmt="%g mT", fontsize=7)
ax[0].set_aspect("equal")
ax[0].set_xlabel("x, along the magnetisation (m)")
ax[0].set_ylabel("z, towards the patient (m)")
ax[0].set_title("imaging plate: field contours, plane y = 0", fontsize=9)
Xg, Yg2 = np.meshgrid(g, g, indexing="ij")
Bxy = bmag(P, np.column_stack([Xg.ravel(), Yg2.ravel(), np.full(Xg.size, centre[2])])).reshape(Xg.shape)
cs = ax[1].contour(Xg, Yg2, Bxy * 1e3, levels=[0.5, 1, 3, 40], colors=["C3", "C1", "C0", "k"])
ax[1].clabel(cs, fmt="%g mT", fontsize=7)
ax[1].set_aspect("equal")
ax[1].set_xlabel("x (m)")
ax[1].set_ylabel("y (m)")
ax[1].set_title("plane through the magnet", fontsize=9)
fig.tight_layout()
fig.savefig(HERE / "fig_contours.png", dpi=130)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for oname in orders:
    d = A[f"insertion: {oname}"]
    ax[0].plot(d["push_per_cube_N"], label=oname[:44], lw=1)
ax[0].set_xlabel("cube number in the insertion order")
ax[0].set_ylabel("largest force against the insertion (N)")
ax[0].legend(fontsize=6)
ax[0].set_title("imaging plate: push needed per cube", fontsize=9)
gg = [float(k.split()[0]) for k in mate]
ax[1].semilogx(gg, list(mate.values()), "o-")
ax[1].set_xlabel("axial gap between the XA half-stacks (mm)")
ax[1].set_ylabel("force on the upper half-stack (N), positive = repelled")
ax[1].set_title("maser magnet XA: closing the half-stacks", fontsize=9)
fig.tight_layout()
fig.savefig(HERE / "fig_assembly.png", dpi=130)

fig, ax = plt.subplots(figsize=(6, 3.8))
rr = np.linspace(0.06, 0.6, 80)
for (shape, n_d), col in zip((("steel ball", 1 / 3), ("5:1 object", 0.0558), ("20:1 needle", 0.0068)), ("C0", "C1", "C3")):
    ax.semilogy(rr, [pull_over_weight(P, centre + np.array([r, 0, 0]), n_d) for r in rr], col, label=shape)
ax.axhline(1.0, color="k", ls="--", lw=0.8)
ax.set_xlabel("distance from the magnet centre along the magnetisation (m)")
ax.set_ylabel("magnetic pull / weight")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "fig_projectile.png", dpi=130)

res["runtime_s"] = time.time() - t_start
write_json(HERE / "results.json", res)
print("done in", round(res["runtime_s"], 1), "s")
