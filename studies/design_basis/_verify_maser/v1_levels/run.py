"""Verifier study 1 - NV- level structure, operating fields, tilt shift, matrix elements, crystal cuts.

Independent of studies/design_basis/gain_medium (no import of nvgm).  Method differs from the
author's: the triplet is written in the Cartesian zero-field basis |Tx>, |Ty>, |Tz>
(S_k)_{ab} = -i eps_{kab}), so D S_z^2 is diag(D, D, 0) and nothing is shared with a
|+1>,|0>,|-1> implementation.  Checks:
  A. validation: eigenvalues for B || z and B perp z against closed forms
  B. ground-state crossing, fields for 1.470 / 9.800 / 9.220 GHz, which level is the pumped one
  C. tilt coefficient by exact diagonalisation and by my own second-order formula
  D. microwave matrix element for B1 perp / parallel to the NV axis, plate orientations
  E. 14N hyperfine line positions at the two operating fields (9x9 exact diagonalisation)
  F. other orientation classes: nearest transition to the maser line
  G. mount C crystal geometry of the resonator memo ({100} plate tilted 35.26 deg about <110>)
Run: .venv/Scripts/python.exe studies/design_basis/_verify_maser/v1_levels/run.py   (about 2 s)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = 2870.0            # MHz (twin default; Felton 2009: 2872.2)
G = 28.025            # MHz/mT (twin default)
res: dict = {"script": "studies/design_basis/_verify_maser/v1_levels/run.py", "D_MHz": D, "gamma_MHz_per_mT": G}

# ---- spin-1 operators in the Cartesian basis (Tx, Ty, Tz): (S_k)_ab = -i eps_kab
eps = np.zeros((3, 3, 3))
for a, b, c_ in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    eps[a, b, c_] = 1.0
    eps[b, a, c_] = -1.0
S = [-1j * eps[k] for k in range(3)]
assert np.allclose(S[0] @ S[1] - S[1] @ S[0], 1j * S[2])           # [Sx, Sy] = i Sz
assert np.allclose(sum(s @ s for s in S), 2 * np.eye(3))            # S(S+1) = 2


def ham(b_vec_mt, d=D):
    """NV axis = z.  H/h in MHz."""
    return d * (S[2] @ S[2]) + G * sum(b * s for b, s in zip(b_vec_mt, S))


def levels(b_mt, theta_deg, d=D):
    t = math.radians(theta_deg)
    e, v = np.linalg.eigh(ham((b_mt * math.sin(t), 0.0, b_mt * math.cos(t)), d))
    return e, v


def classify(v):
    """index of the eigenvector with the largest |Tz> (= ms 0) weight."""
    return int(np.argmax(np.abs(v[2, :]) ** 2))


# ---------------------------------------------------------------- A validation
val = {}
err = 0.0
for b in np.linspace(1.0, 500.0, 500):
    e, _ = levels(b, 0.0)
    exact = np.sort([0.0, D + G * b, D - G * b])
    err = max(err, float(np.abs(e - exact).max()))
val["aligned_levels_max_abs_err_MHz"] = err
err = 0.0
for b in np.linspace(1.0, 500.0, 500):
    e, _ = levels(b, 90.0)
    x = G * b
    exact = np.sort([D, 0.5 * (D + math.sqrt(D * D + 4 * x * x)), 0.5 * (D - math.sqrt(D * D + 4 * x * x))])
    err = max(err, float(np.abs(e - exact).max()))
val["perpendicular_levels_max_abs_err_MHz"] = err
res["validation"] = val

# ---------------------------------------------------------------- B operating fields
b_cross = D / G
res["ground_state_crossing_mT"] = b_cross
ops = {}
for f in (1470.0, 9800.0, 9220.0):
    b = (f + D) / G
    e, v = levels(b, 0.0)
    i0 = classify(v)
    # the pumped level is ms = 0 (|Tz>); the maser partner is the level f below it
    order = int(np.sum(e < e[i0] - 1e-6))            # how many levels lie below ms = 0
    lower = e[i0] - e[:i0].max() if i0 > 0 else None
    ops[f"{f / 1000:.3f} GHz"] = {"B_mT": b, "levels_MHz": e.tolist(), "index_of_ms0_from_bottom": i0,
                                  "levels_below_ms0": order, "gap_to_level_below_MHz": lower,
                                  "ms0_is_upper_level_of_the_line": bool(i0 > 0 and abs(lower - f) < 1e-6)}
# the same 1.470 GHz below the crossing
b_low = (D - 1470.0) / G
e, v = levels(b_low, 0.0)
i0 = classify(v)
ops["1.470 GHz below crossing"] = {"B_mT": b_low, "levels_MHz": e.tolist(), "index_of_ms0_from_bottom": i0,
                                   "ms0_is_lowest_level": bool(i0 == 0), "gap_to_level_above_MHz": float(e[1] - e[0])}
res["operating_points"] = ops
# Felton constants: D 2872.2 MHz, g 2.0029 -> gamma = g mu_B / h
g_felton = 2.0029 * 13.99624493
res["fields_with_Felton_constants_mT"] = {f"{f / 1000:.3f} GHz": (f + 2872.2) / g_felton for f in (1470.0, 9800.0)}

# ---------------------------------------------------------------- C tilt coefficient


def line(b, th):
    """0 <-> -1 line: ms=0-like level minus the level adjacent to it that connects to ms=-1."""
    e, v = levels(b, th)
    i0 = classify(v)
    if G * b > D:
        return e[i0] - e[i0 - 1]
    return e[i0 + 1] - e[i0]


def pt2(b):
    """my second-order formula, MHz per rad^2 (derived in the report):
    above the crossing  df = theta^2 [ -x/2 + x^2/2 (2/(x-D) - 1/(x+D)) ],  x = gamma B
    below the crossing  df = theta^2 [ +x/2 + x^2/2 (2/(D-x) + 1/(D+x)) ]"""
    x = G * b
    if x > D:
        return -x / 2 + x * x / 2 * (2 / (x - D) - 1 / (x + D))
    return x / 2 + x * x / 2 * (2 / (D - x) + 1 / (D + x))


tilt = {}
for b in ((1470.0 + D) / G, (9800.0 + D) / G, b_low, 50.0):
    th = 0.05
    exact = (line(b, th) - line(b, 0.0)) / th**2
    ana = pt2(b) * (math.pi / 180) ** 2
    tilt[f"{b:.3f} mT"] = {"exact_MHz_per_deg2_at_0.05deg": exact, "second_order_MHz_per_deg2": ana, "rel_diff": exact / ana - 1,
                           "shift_MHz_at_0.2_0.5_1.0_deg": [line(b, t) - line(b, 0.0) for t in (0.2, 0.5, 1.0)]}
res["tilt"] = tilt
# anticrossing gap at the crossing for 1 degree: sqrt(2) gamma B sin(theta)
e, _ = levels(b_cross, 1.0)
res["anticrossing_gap_at_crossing_1deg_MHz"] = {"exact_min_gap": float(min(np.diff(e))),
                                               "formula_sqrt2_gammaB_sin": math.sqrt(2) * G * b_cross * math.sin(math.radians(1.0))}
# width budget of GM-05a: tilt x direction spread for 0.1 FWHM (FWHM 0.637 MHz): 2 k t0 dt = 0.0637
res["tilt_times_spread_deg2_for_0.1_FWHM"] = {k: 0.0637 / (2 * v["second_order_MHz_per_deg2"]) for k, v in tilt.items()}

# ---------------------------------------------------------------- D matrix elements


def m2(b, th, b1_dir):
    """|<0-like| S.n |(-1)-like>|^2 for unit vector n in the NV frame."""
    e, v = levels(b, th)
    i0 = classify(v)
    j = i0 - 1 if G * b > D else i0 + 1
    op = sum(n * s for n, s in zip(b1_dir, S))
    return float(abs(v[:, i0].conj() @ op @ v[:, j]) ** 2)


b_l, b_x = (1470.0 + D) / G, (9800.0 + D) / G
mel = {}
for lab, b in (("154.86 mT", b_l), ("452.10 mT", b_x), ("49.955 mT", b_low)):
    mel[lab] = {"B1_perp_axis_x": m2(b, 0.0, (1, 0, 0)), "B1_perp_axis_y": m2(b, 0.0, (0, 1, 0)), "B1_along_axis": m2(b, 0.0, (0, 0, 1)),
                "tilt_1deg_B1_perp_to_tilt_plane": m2(b, 1.0, (0, 1, 0)), "tilt_1deg_B1_in_tilt_plane": m2(b, 1.0, (1, 0, 0))}
res["matrix_element_squared"] = mel
# plate orientations: gain ~ M2 * sin^2(angle between B1 and NV axis); cavity axis = B1 direction
n111 = np.array([[1, 1, 1], [-1, -1, 1], [1, -1, -1], [-1, 1, -1]]) / math.sqrt(3)


def sin2(axis, nv):
    c = float(np.dot(axis / np.linalg.norm(axis), nv))
    return 1 - c * c


res["plate_orientation"] = {
    "{100} plate flat, cavity axis [001]: sin^2(B1, each <111>)": [sin2(np.array([0, 0, 1.0]), n) for n in n111],
    "angle_of_<111>_to_[001]_deg": math.degrees(math.acos(1 / math.sqrt(3))),
    "{111} plate flat, cavity axis [111]: sin^2 for the [111] class": sin2(np.array([1, 1, 1.0]), n111[0]),
    "{111} plate flat: sin^2 for the other three classes": [sin2(np.array([1, 1, 1.0]), n) for n in n111[1:]],
    "cavity axis along in-plane [1-10] of a {100} plate: sin^2 for the 4 classes": [sin2(np.array([1, -1, 0.0]), n) for n in n111],
}

# ---------------------------------------------------------------- E 14N hyperfine (9x9)
A_PAR, A_PERP, P_Q, GN = -2.14, -2.70, -5.01, 3.077e-3   # MHz, Felton 2009; gamma_n MHz/mT
# electron |+1>,|0>,|-1> basis here (independent of the Cartesian block above), nucleus I = 1
sz = np.diag([1.0, 0.0, -1.0])
sp = np.array([[0, math.sqrt(2), 0], [0, 0, math.sqrt(2)], [0, 0, 0]], float)
sx, sy = (sp + sp.T) / 2, (sp - sp.T) / 2j
I3 = np.eye(3)


def ham_hf(b_par):
    h = D * np.kron(sz @ sz, I3) + G * b_par * np.kron(sz, I3)
    h = h + A_PAR * np.kron(sz, sz) + A_PERP * (np.kron(sx, sx) + np.kron(sy, sy)).real
    h = h + P_Q * np.kron(I3, sz @ sz - 2.0 / 3.0 * I3) - GN * b_par * np.kron(I3, sz)
    return h


hf = {}
for lab, b in (("154.86 mT", b_l), ("452.10 mT", b_x)):
    e, v = np.linalg.eigh(ham_hf(b))
    w = np.abs(v) ** 2
    ms = np.array([w[0:3].sum(0), w[3:6].sum(0), w[6:9].sum(0)]).argmax(0)       # 0:+1, 1:0, 2:-1
    mi = np.array([w[[0, 3, 6]].sum(0), w[[1, 4, 7]].sum(0), w[[2, 5, 8]].sum(0)]).argmax(0)
    lines = []
    for m in range(3):
        e0 = e[(ms == 1) & (mi == m)][0]
        em = e[(ms == 2) & (mi == m)][0]
        lines.append(e0 - em)
    centre = G * b - D
    hf[lab] = {"line_offsets_MHz_mI_+1_0_-1": [x - centre for x in lines]}
res["hyperfine_14N"] = hf

# ---------------------------------------------------------------- F other orientation classes
oth = {}
for lab, b, f in (("154.86 mT", b_l, 1470.0), ("452.10 mT", b_x, 9800.0)):
    e, _ = levels(b, math.degrees(math.acos(-1 / 3)))          # 109.47 deg
    tr = sorted([e[1] - e[0], e[2] - e[1], e[2] - e[0]])
    oth[lab] = {"transitions_GHz": [t / 1e3 for t in tr], "nearest_to_maser_line_GHz": min(abs(t - f) for t in tr) / 1e3}
# scan 103..600 mT: does any transition of the 109.47-degree classes cross the aligned 0/-1 line?
mind = 1e9
for b in np.linspace(103.0, 600.0, 4971):
    e, _ = levels(b, math.degrees(math.acos(-1 / 3)))
    f = G * b - D
    mind = min(mind, min(abs(t - f) for t in (e[1] - e[0], e[2] - e[1], e[2] - e[0])))
oth["min_distance_103_to_600_mT_MHz"] = mind
res["other_classes"] = oth

# ---------------------------------------------------------------- G mount C geometry
n = np.array([0, 0, 1.0])                      # plate normal
t = np.array([1, -1, 0.0]) / math.sqrt(2)      # in-plane <110> = tilt axis
u = np.array([1, 1, 0.0]) / math.sqrt(2)
th = math.atan(1 / math.sqrt(2))               # 35.26 deg
axis = math.cos(th) * n - math.sin(th) * u     # resonator axis in crystal coordinates
nv = np.array([1, 1, 1.0]) / math.sqrt(3)
n_sap, n_dia = 1.77, 2.42
inc = th                                       # angle of incidence = plate tilt
refr = math.asin(n_sap * math.sin(inc) / n_dia)
l_abs = 0.48
geo = {"tilt_deg": math.degrees(th), "axis_in_crystal_coordinates_times_sqrt6": (axis * math.sqrt(6)).tolist(),
       "axis_dot_[111]": float(axis @ nv), "axis_is_<112>": bool(np.allclose(np.abs(axis * math.sqrt(6)), [1, 1, 2])),
       "tilt_axis_dot_[111]": float(t @ nv),
       "angle_of_second_in_plane_<111>_to_axis_deg": math.degrees(math.acos(abs(axis @ (np.array([-1, -1, 1.0]) / math.sqrt(3))))),
       "refraction_angle_in_diamond_deg": math.degrees(refr), "path_per_0.5mm_plate_mm": 0.5 / math.cos(refr),
       "path_two_plates_mm": 1.0 / math.cos(refr)}
for lab, path in (("mount C 1.10 mm", 1.0 / math.cos(refr)), ("mount A 2.10 mm", 2.10), ("L-band bar 4.1 mm", 4.1)):
    geo[f"face_to_middle_pump_ratio_two_sided_{lab}"] = math.cosh(path / (2 * l_abs))
geo["path_for_ratio_2_mm"] = 2 * l_abs * math.acosh(2.0)
geo["single_pass_0.5mm_front_to_back"] = math.exp(0.5 / l_abs)
# Fresnel reflection, s polarisation (E along the tilt axis, i.e. perpendicular to the plane of incidence), sapphire -> diamond
ci, ct = math.cos(inc), math.cos(refr)
geo["fresnel_Rs_sapphire_diamond_direct"] = ((n_sap * ci - n_dia * ct) / (n_sap * ci + n_dia * ct)) ** 2
# ellipse 2.50 x 3.06 in a 3 x 3 plate with <100> edges, axes on the plate diagonals; projected along the beam it is a circle?
geo["ellipse_minor_over_major"] = 2.50 / 3.06
geo["cos_tilt"] = math.cos(th)
geo["ellipse_volume_two_plates_mm3"] = 2 * math.pi * 1.25 * 1.53 * 0.5
res["mount_C_geometry"] = geo

# ---------------------------------------------------------------- H impurity lines of the sapphire rods
# Not in either memo: the rods sit in the strongest RF field with their c axis perpendicular to B0, the geometry of
# the classic ruby maser.  Do Cr3+ or Fe3+ lines fall on the maser frequency?  Spin-Hamiltonian constants from memory
# (Cr3+: S 3/2, 2|D| 11.49 GHz, g 1.987; Fe3+: S 5/2, D 5.03 GHz, g 2.003, cubic terms dropped): UNVERIFIED, screening only.
def spin_ops(sv):
    mv = np.arange(sv, -sv - 1, -1)
    sp_ = np.zeros((len(mv), len(mv)))
    for i in range(1, len(mv)):
        sp_[i - 1, i] = math.sqrt(sv * (sv + 1) - mv[i] * (mv[i] + 1))
    return np.diag(mv), (sp_ + sp_.T) / 2


def impurity_lines(sv, d_ghz, gfac, b_t, theta_deg):
    szz, sxx = spin_ops(sv)
    t = math.radians(theta_deg)
    hh = d_ghz * (szz @ szz) + gfac * 13.99624 * b_t * (math.cos(t) * szz + math.sin(t) * sxx)
    ee = np.linalg.eigvalsh(hh)
    return sorted(float(ee[j] - ee[i]) for i in range(len(ee)) for j in range(i + 1, len(ee)))


imp = {}
for lab, b_t, f in (("452.10 mT, 9.80 GHz", 0.4521, 9.8), ("154.86 mT, 1.47 GHz", 0.15486, 1.47)):
    row = {}
    for ion, sv, dd, gg in (("Cr3+", 1.5, -5.7465, 1.987), ("Fe3+", 2.5, 5.03, 2.003)):
        for th in (90.0, 85.0, 80.0):
            ln = impurity_lines(sv, dd, gg, b_t, th)
            row[f"{ion} c-axis at {th:.0f} deg to B0"] = {"nearest_line_GHz": min(ln, key=lambda x: abs(x - f)),
                                                          "distance_GHz": min(abs(x - f) for x in ln)}
    imp[lab] = row
res["sapphire_rod_impurity_lines_screening"] = imp

(HERE / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
print(json.dumps(res, indent=1))
