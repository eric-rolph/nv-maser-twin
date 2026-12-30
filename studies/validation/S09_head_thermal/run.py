"""S09 - head temperature and magnet drift.

A three-dimensional transient heat model of the imaging head as the design basis describes it
(square plate of cubes in a rectangular housing, wound coil in its former, foil, gradient board,
front-end board in the bay) on layered, perfused tissue (Pennes bioheat equation).

  V  the solver against closed forms (steady and transient, with and without perfusion, with a
     radiating gap), its energy balance, its grid convergence in steady state and in a fault, the
     superposition of a fault against a direct run, and the head as a body of revolution against
     the independent model of the second verification
  S  steady states: face temperature and allowed RF power for formers of 0.2 to 20 W/m/K, for a
     hollow and a solid housing front, with still air and with radiation in the bay, tissue
     stacks, rooms, and two ways of sharing the RF loss
  T  transients: the RF limit switched on in a seated head; a cold head put on skin
  F  faults: transmitter stuck at peak power, a gradient channel stuck at its current limit, and
     what a face-temperature trip sees at five sensor positions
  M  magnet: temperature of every cube, remanence, drift of the Larmor frequency and of the
     slice depth, and the sensor and table that hold the slice

Run:   python studies/validation/S09_head_thermal/run.py            (see README.md for the measured time; one thread, 1.5 GB)
       python studies/validation/S09_head_thermal/run.py --quick    (coarse grid, fewer cases, under a minute)
       python studies/validation/S09_head_thermal/run.py --grid 0.5 (every case of the full run on a coarser grid; 0.75 is the study grid)
Writes results.json and fig_*.png next to this file.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")

import matplotlib

matplotlib.use("Agg")
import magpylib as magpy  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.special import erfc  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from fv3d import FV3D, lines  # noqa: E402
from head import MATERIALS, MM, STACKS, TISSUES, Head, Spec  # noqa: E402
from vp import ROOT, Record, basis  # noqa: E402

QUICK = "--quick" in sys.argv
t_start = time.time()
b = basis()
rec = Record("S09", "Head temperature and magnet drift", __file__, quick=QUICK)
C0 = 273.15
REFINE = 0.25 if QUICK else (float(sys.argv[sys.argv.index("--grid") + 1]) if "--grid" in sys.argv else 0.75)
PER = 8                                                  # time steps per doubling of the step
SECOND = "studies/design_basis/_verify_basis_safety"
trapezoid = getattr(np, "trapezoid", None) or np.trapz   # NumPy 2 renamed it; the project allows NumPy 1.24


def say(*a):
    print(f"[{time.time() - t_start:6.1f} s]", *a, flush=True)


def parsed(group, item, field_, pattern, meaning):
    """A number that the design basis carries only inside a text: found with `pattern`, or an error that says what was expected."""
    text = b[group][item][field_]
    m = re.search(pattern, text)
    if m is None:
        raise ValueError(f"{item}, field '{field_}', no longer contains {meaning} in the form /{pattern}/; the text is now: {text!r}. "
                         "Adapt the pattern in studies/validation/S09_head_thermal/run.py to the new wording.")
    return float(m.group(1))


def second(study, *path):
    """A number of the second verification of the design basis, read from its results file (read-only evidence in this repository)."""
    d = json.loads((ROOT / SECOND / study / "results.json").read_text(encoding="utf-8"))
    for key in path:
        if key not in d:
            raise KeyError(f"{SECOND}/{study}/results.json has no entry {' / '.join(path)}: update the path in studies/validation/S09_head_thermal/run.py")
        d = d[key]
    return d


# ====================================================================== inputs
T_LIMIT = b["safe_face_temperature_max_K"] - C0
T_NEVER = b["safe_face_temperature_never_exceed_K"] - C0
T_TRIP = b["safe_face_trip_K"] - C0
TRIP_TOL = parsed("requirements", "REQ-SAF-002", "tolerance", r"([\d.]+)", "the tolerance of the trip in kelvin")
P_RF = b["rf_average_power_limit_W"]
P_RF_LONG = b["rf_average_power_limit_long_session_W"]
P_HEAD_BUDGET = b["sys_head_power_avg_budget_W"]
P_HEAD_MAX = b["sys_head_power_avg_max_W"]
P_PEAK = b["rf_peak_power_min_W"]
P_PROTOCOL = list(b["rf_average_power_model_W"])
I_GRAD_LIMIT = b["grad_current_hardware_limit_A"]
ALPHA_BR = b["plate_temperature_coefficient_per_K"]
DEPTHS = list(b["plate_depth_m"])
LARMOR = list(b["plate_larmor_Hz"])
SENSOR_RES = parsed("requirements", "REQ-PLT-009", "value", r"resolution ([\d.]+) K", "the sensor resolution ('resolution 0.5 K')")
TABLE_MIN = parsed("requirements", "REQ-PLT-009", "value", r"every ([\d.]+) min", "the table interval ('every 2 min')")
TABLE_K = parsed("requirements", "REQ-PLT-009", "value", r"min or ([\d.]+) K", "the table step ('2 min or 0.5 K')")
SLICE_HOLD = parsed("validation", "T-V12", "method", r"within ([\d.]+) mm", "the slice tolerance ('within 0.1 mm')") * MM
DZ_BASIS = parsed("requirements", "REQ-PLT-009", "basis", r"([\d.]+) mm of depth per kelvin at 10 mm", "the depth shift per kelvin at 10 mm") * MM
LONG_SESSION_S = parsed("requirements", "REQ-RFC-011", "value", r"exceed ([\d.]+) min", "the session length up to which the full limit applies ('exceed 60 min')") * 60.0
T_BLOOD, T_ROOM = 37.0, 25.0

for key in ("safe_face_temperature_max_K", "safe_face_temperature_never_exceed_K", "safe_face_trip_K", "rf_average_power_limit_W",
            "rf_average_power_limit_long_session_W", "sys_head_power_avg_budget_W", "sys_head_power_avg_max_W", "rf_peak_power_min_W",
            "rf_average_power_model_W", "grad_current_hardware_limit_A", "plate_temperature_coefficient_per_K", "coil_former_conductivity_min_W_per_m_K",
            "plate_cube_edge_m", "plate_pitch_m", "plate_face_to_skin_m", "head_cover_thickness_m", "coil_wire_centre_to_skin_m", "rf_shield_behind_coil_m",
            "rf_shield_copper_thickness_min_m", "grad_board_behind_skin_m", "safe_wall_pole_end_min_m", "safe_wall_other_faces_min_m", "plate_remanence_T"):
    rec.input(key, b[key], "design_basis.yaml")
rec.input("trip tolerance K; sensor resolution K; table interval min and K; slice to hold m; depth shift per kelvin at 10 mm, m; long session s",
          [TRIP_TOL, SENSOR_RES, TABLE_MIN, TABLE_K, SLICE_HOLD, DZ_BASIS, LONG_SESSION_S], "parsed from the texts of REQ-SAF-002, REQ-PLT-009, T-V12 and REQ-RFC-011 in design_basis.yaml")
rec.input("grid factor (0.75 is the study grid, 0.25 the quick one)", REFINE, "command line")
import numba  # noqa: E402

rec.input("numba version (it compiles the linear solver)", numba.__version__, "installed package")
EXTRA = dict(housing=(0.126, 0.118, 0.038), former_diameter=0.044, board_outline=(0.082, 0.106), fe_board=(0.060, 0.045, 0.0016), tray_wall=0.002,
             grad_x_section=(0.010, 0.036, -0.030, 0.030), grad_y_section=(0.001, 0.036, 0.001, 0.030), grad_band=8 * 0.8e-3)
rec.input("housing outline m", EXTRA["housing"], "DESIGN_BASIS.md 3.2 'about 126 x 118 x 38 mm (E)'; not in the YAML")
rec.input("former diameter m (5 mm thick: cover to foil)", EXTRA["former_diameter"], "DESIGN_BASIS.md 3.2 '44 mm x 5 mm'; not in the YAML")
rec.input("gradient board and foil outline m; front-end board m; tray wall m", [EXTRA["board_outline"], EXTRA["fe_board"], EXTRA["tray_wall"]],
          "second verification, safety report 4.2 (82 x 106 mm board, 60 x 45 x 1.6 mm front-end board, 2 mm tray); E")
GRAD = dict(turns=8, pitch=0.8e-3, track=(0.6e-3, 0.07e-3), rho_cu=1.72e-8)
rec.input("gradient sections: Gx x 10..36 mm, y -30..30 mm (two); Gy x 1..36 mm, y 1..30 mm (four); 8 turns at 0.8 mm pitch, track 0.6 x 0.07 mm", GRAD,
          "imaging memo 4.6 as quoted by the second verification, safety report (b06); not in the YAML")
MEMO_W = {"diode bias and loss of the passive switch": 0.35, "preamplifier and line driver": 0.30, "sensors": 0.05, "gradient board": 0.10}
rec.input("dissipation outside the coil as the system memo lists it, W", MEMO_W, "system memo 4.2 (E)")
P_OTHER = P_HEAD_BUDGET - P_RF                           # what the budget of the basis leaves for everything but the RF loss
if P_OTHER <= 0:
    raise ValueError(f"sys_head_power_avg_budget_W ({P_HEAD_BUDGET} W) does not exceed rf_average_power_limit_W ({P_RF} W): the basis leaves no power for the "
                     "electronics of the head, so 'the limits of the basis' is not a state this study can compute")
SCALE = P_OTHER / sum(MEMO_W.values())                   # 1 as long as the budget is the RF limit plus the items of the memo
P_BOARD = SCALE * MEMO_W["gradient board"]
P_FE = P_OTHER - P_BOARD
P_BIAS = SCALE * MEMO_W["diode bias and loss of the passive switch"]
rec.input("dissipation outside the coil used here: front-end board W, gradient board W", [P_FE, P_BOARD],
          "sys_head_power_avg_budget_W minus rf_average_power_limit_W, shared between the two boards in the proportions of the memo items")
if abs(SCALE - 1.0) > 1e-6:
    rec.note(f"The head budget of the basis ({P_HEAD_BUDGET:g} W) is not its RF limit ({P_RF:g} W) plus the {sum(MEMO_W.values()):g} W the system memo lists for the "
             f"electronics: the electronics were scaled by {SCALE:.3f} so that 'the limits of the basis' stays the state the basis defines.")
LOSS_SHARE = dict(wire=(60.16 + 15.03) / 112.38, foil=22.19 / 112.38, tank=14.16 / 112.38, tissue=0.85 / 112.38)
rec.input("shares of the RF loss at the 10 mm station: wire, foil, capacitors and joints, tissue", LOSS_SHARE,
          "second verification, signal report 4.2 (60.16 + 15.03, 22.19, 14.16, 0.85 of 112.38 mohm); the basis puts all of it into the wire")
rec.input("materials: conductivity W/m/K and heat capacity J/m3/K", MATERIALS,
          "E; magnet 5.9 / 6.75 W/m/K and 3.5 MJ/m3/K from the N52 data sheet as read by the safety report (L there); copper, air, polycarbonate, laminate handbook values")
rec.input("tissues: conductivity, heat capacity, perfusion coefficient W/m3/K", TISSUES,
          "E, UNVERIFIED: values of the kind tabulated in the IT'IS tissue database, written from memory (the database pages could not be read); "
          "'muscle-like (panel)' is the single tissue of the system memo")
rec.input("films W/m2/K: housing to room, free skin to room; blood and room temperature C", [9.0, 8.0, T_BLOOD, T_ROOM], "system memo 4.3 (E)")
N52_MAX_C = 80.0
rec.input("largest working temperature of the cubes C", N52_MAX_C, "vendor rating quoted by the system memo; the vendor page was not opened here: UNVERIFIED")
SIGMA, T_BAY_MEAN = 5.670374419e-8, 305.0
H_BLACK = 4 * SIGMA * T_BAY_MEAN**3
EMISSIVITY = {"housing": 0.9, "tray": 0.9, "front": 0.9, "former": 0.9, "board": 0.9, "front-end": 0.9, "foil": 0.05, "coil": 0.05, "magnet": 0.1}
rec.input("radiation inside the housing: emissivity by surface; mean temperature K; 4 sigma T^3 in W/m2/K", [EMISSIVITY, T_BAY_MEAN, H_BLACK],
          "E, handbook class: plastics, laminate with solder mask and a painted or lacquered can about 0.9; bare copper 0.05; plated magnet 0.1. "
          "'front-end' is the front-end board with its can, taken as painted; a bare metal can is a case of its own")
E_BARE_CAN = 0.1
K_BAY_SECOND = 0.09
rec.input("bare metal can: emissivity; one conductivity for all bay air in the second verification W/m/K", [E_BARE_CAN, K_BAY_SECOND],
          "E; safety report 4.5 ('bay with radiation, 0.09 W/m/K effective')")


def spec(**kw):
    kw = {**EXTRA, **kw}
    return Spec(cube=b["plate_cube_edge_m"], pitch=b["plate_pitch_m"], n_along=b["plate_cubes_along_b0_count"], n_across=b["plate_cubes_across_count"],
                face_to_skin=b["plate_face_to_skin_m"], cover=b["head_cover_thickness_m"], wire_centre=b["coil_wire_centre_to_skin_m"],
                wire_diameter=b["coil_wire_diameter_m"], coil_r_in=b["coil_radius_inner_m"], coil_r_out=b["coil_radius_outer_m"],
                coil_turns=b["coil_turns_count"], shield_behind_coil=b["rf_shield_behind_coil_m"], shield_copper=b["rf_shield_copper_thickness_min_m"],
                board_behind_skin=b["grad_board_behind_skin_m"], wall_pole=b["safe_wall_pole_end_min_m"], wall_other=b["safe_wall_other_faces_min_m"],
                refine=kw.pop("refine", REFINE), emissivity=kw.pop("emissivity", EMISSIVITY), radiation_h_black=H_BLACK, **kw)


# ====================================================================== V solver checks
say("V solver checks")


def slab_1d(zl, k, cap, perf=0.0):
    g = FV3D([0.0, 1.0], [0.0, 1.0], zl)
    g.paint(np.ones(g.shape, dtype=bool), name="slab", k=k, cap=cap, perf=perf)
    return g


# V1 two layers with a film on each side: exact for this scheme
g = FV3D([0.0, 1.0], [0.0, 1.0], lines([0.0, 0.004, 0.010], lambda z: 0.0005))
g.paint(g.Z < 0.004, name="a", k=0.2, cap=1e6)
g.paint(g.Z > 0.004, name="b", k=5.0, cap=1e6)
g.film(np.ones(g.shape, dtype=bool), 2, -1, 8.0, "room")
g.film(np.ones(g.shape, dtype=bool), 2, +1, 25.0, "blood")
g.assemble()
u = g.steady(37.0 * g.rhs["blood"] + 25.0 * g.rhs["room"])
r_tot = 1 / 8.0 + 0.004 / 0.2 + 0.006 / 5.0 + 1 / 25.0
rec.validate("steady flux through two layers with a film on each side", g.film_flow(u, "room", 25.0), 12.0 / r_tot, 1e-8, "series resistance, closed form")
k_if = int(np.nonzero(g.c[2] < 0.004)[0][-1])
rec.validate("temperature on the face between the two layers (the read-out used for the patient-contact face)", float(g.interface(u, 2, k_if)[0, 0]),
             25.0 + 12.0 / r_tot * (1 / 8.0 + 0.004 / 0.2), 1e-8, "series resistance, closed form")
rec.validate("temperature at a point between cell centres (the read-out used for the sensors), in the second layer", float(u[g.point_weights((0.5, 0.5, 0.0071))[0]]
             @ g.point_weights((0.5, 0.5, 0.0071))[1]), 25.0 + 12.0 / r_tot * (1 / 8.0 + 0.004 / 0.2 + 0.0031 / 5.0), 1e-8, "linear profile inside a layer, closed form")

# V1b two radiating air gaps with a board between them, walls of unequal emissivity: q = dT / sum of resistances, each gap k/L + h_black / (1/e1 + 1/e2 - 1)
zg = [0.0, 0.002, 0.007, 0.0086, 0.0157, 0.0177]
g = FV3D([0.0, 1.0], [0.0, 1.0], lines(zg, lambda z: 0.0005))
for z0_, z1_, name, kk in ((zg[0], zg[1], "tray", 0.4), (zg[1], zg[2], "bay", 0.026), (zg[2], zg[3], "front-end", 0.35), (zg[3], zg[4], "bay", 0.026), (zg[4], zg[5], "housing", 0.2)):
    g.paint((g.Z > z0_) & (g.Z < z1_), name=name, k=kk, cap=1e6)
eps_t = {"tray": 0.9, "front-end": 0.1, "housing": 0.8}
g.radiate(g.where("bay"), eps_t, H_BLACK)
g.film(np.ones(g.shape, dtype=bool), 2, -1, None, "blood")
g.film(np.ones(g.shape, dtype=bool), 2, +1, None, "room")
g.assemble()
u = g.steady(40.0 * g.rhs["blood"] + 30.0 * g.rhs["room"])


def gap_h(length, e1, e2):
    return 0.026 / length + H_BLACK / (1 / e1 + 1 / e2 - 1)


r_gaps = 0.002 / 0.4 + 1 / gap_h(0.005, 0.9, 0.1) + 0.0016 / 0.35 + 1 / gap_h(0.0071, 0.1, 0.8) + 0.002 / 0.2
rec.validate("steady flux through two radiating air gaps with a board between them (walls of emissivity 0.9, 0.1, 0.8)", g.film_flow(u, "room", 30.0), 10.0 / r_gaps, 1e-8,
             "two grey parallel walls per gap, linearised: k / L + 4 sigma T^3 / (1/e1 + 1/e2 - 1); the board acts as a radiation shield")

# V2 perfused layer, heated at the surface, fixed temperature at the bottom: T_s - T_b = q tanh(m L) / (k m)
kt, wt, lt, q0 = 0.5, 2700.0, 0.05, 100.0
g = slab_1d(lines([0.0, 0.0001, 0.005, lt], lambda z: 0.0001 if z < 0.0001 else (0.00025 if z < 0.005 else 0.001)), kt, 3.78e6, wt)
g.source("flux", g.Z < 0.0001)
g.film(np.ones(g.shape, dtype=bool), 2, +1, None, "blood")
g.assemble()
u = g.steady(q0 * g.rhs["flux"])
mt = math.sqrt(wt / kt)
zc = g.c[2][0]
exact = q0 / (kt * mt) * math.sinh(mt * (lt - zc)) / math.cosh(mt * lt)
rec.validate("steady perfused layer heated at its surface (bioheat term)", float(u[0]), exact, 2e-3, "q sinh(m (L - z)) / (k m cosh(m L))")

# V3 one eighth of a cube with a uniform source and cold walls: tests three-dimensional conduction and the symmetry planes
side, kc, qv = 0.04, 2.0, 5.0e4
n3 = 24
ax = np.linspace(0.0, side / 2, n3 + 1)
g = FV3D(ax, ax, ax)
g.paint(np.ones(g.shape, dtype=bool), name="cube", k=kc, cap=2.0e6)
for axis in range(3):
    g.film(np.ones(g.shape, dtype=bool), axis, +1, None, "wall")
g.source("heat", np.ones(g.shape, dtype=bool))
g.symmetry = 8
g.assemble()
u = g.steady(qv * side**3 * g.rhs["heat"])
odd = np.arange(1, 400, 2)
sgn = (-1.0) ** ((odd - 1) // 2)
ll, mm_, nn = np.meshgrid(odd, odd, odd, indexing="ij", sparse=True)
s3 = (sgn[:, None, None] * sgn[None, :, None] * sgn[None, None, :] / (ll * mm_ * nn * (ll**2 + mm_**2 + nn**2))).sum()
centre_exact = 64 * qv * side**2 / (kc * math.pi**5) * s3
# the first cell centre is half a cell from the cube centre: extrapolate with the two nearest cells along the diagonal (even function)
uf = g.full(u)
centre = uf[0, 0, 0] + (uf[0, 0, 0] - uf[1, 1, 1]) / 8.0
rec.validate("steady cube with a uniform source, cold walls (three dimensions, symmetry planes)", float(centre), centre_exact, 5e-3,
             "Fourier series, 0.0562 q L^2 / k")
u_cool0 = np.ones(g.n)


def cube_cooling(t):
    al = kc / 2.0e6
    s1 = (4 / (odd * math.pi) * sgn * np.exp(-al * (odd * math.pi / side) ** 2 * t)).sum()
    return s1**3


# V4 the same cube cooling from a uniform temperature: product solution (three dimensions, time stepping)
tau_c = side**2 / (math.pi**2 * kc / 2.0e6)


def ladder(dt0, t_end, per=PER):
    out, t, dt = [], 0.0, dt0
    while t < t_end * (1 - 1e-9):
        for _ in range(per):
            t += dt
            out.append((t, 1))
            if t >= t_end * (1 - 1e-9):
                break
        dt *= 2.0
    return out


got = {}
g.transient([(np.zeros(g.n), u_cool0)], ladder(tau_c / 400, 1.2 * tau_c), lambda i, uu, t: got.__setitem__(t, g.full(uu)))
worst = 0.0
for t, f in got.items():
    if t < 0.05 * tau_c:
        continue
    c_num = f[0, 0, 0] + (f[0, 0, 0] - f[1, 1, 1]) / 8.0
    worst = max(worst, abs(c_num - cube_cooling(t)) / cube_cooling(t))
rec.validate("transient cooling of a cube, centre temperature from 0.05 to 1.2 time constants (worst)", 1.0 + worst, 1.0, 1e-2,
             "product of slab series; same time ladder as the study")

# V5 half space with a flux switched on at the surface: T(z, t) = (2 q sqrt(a t / pi) / k) exp(-z^2 / 4 a t) - (q z / k) erfc(z / 2 sqrt(a t))
ks, cs = 0.5, 3.78e6
g = slab_1d(lines([0.0, 0.0001, 0.004, 0.02, 0.2], lambda z: 0.0001 if z < 0.0001 else (0.0002 if z < 0.004 else (0.001 if z < 0.02 else 0.01))), ks, cs)
g.source("flux", g.Z < 0.0001)
g.assemble()
got = {}
g.transient([(q0 * g.rhs["flux"], None)], ladder(0.05, 1000.0), lambda i, uu, t: got.__setitem__(t, uu[0]))
al, zc, worst = ks / cs, g.c[2][0], 0.0
for t, v in got.items():
    if t < 5.0:
        continue
    ex = 2 * q0 * math.sqrt(al * t / math.pi) / ks * math.exp(-zc**2 / (4 * al * t)) - q0 * zc / ks * erfc(zc / (2 * math.sqrt(al * t)))
    worst = max(worst, abs(v - ex) / ex)
rec.validate("transient half space, flux switched on at the surface, 5 s to 1000 s (worst)", 1.0 + worst, 1.0, 1e-2, "Carslaw and Jaeger 2.9 (closed form)")

# V6 the same with perfusion: T_s(t) = q erf(sqrt(w t / c)) / sqrt(k w)
g = slab_1d(lines([0.0, 0.0001, 0.004, 0.02, 0.2], lambda z: 0.0001 if z < 0.0001 else (0.0002 if z < 0.004 else (0.001 if z < 0.02 else 0.01))), ks, cs, wt)
g.source("flux", g.Z < 0.0001)
g.assemble()
got = {}
g.transient([(q0 * g.rhs["flux"], None)], ladder(0.05, 6000.0), lambda i, uu, t: got.__setitem__(t, uu[0]))
worst, tau_p = 0.0, cs / wt
for t, v in got.items():
    if t < 5.0:
        continue
    a1, a2 = zc / (2 * math.sqrt(al * t)), math.sqrt(t / tau_p)
    ex = q0 / (2 * ks * mt) * (math.exp(-mt * zc) * erfc(a1 - a2) - math.exp(mt * zc) * erfc(a1 + a2))
    worst = max(worst, abs(v - ex) / ex)
rec.validate("transient perfused half space, flux switched on at the surface, 5 s to 6000 s (worst)", 1.0 + worst, 1.0, 1e-2,
             "q [exp(-m z) erfc(z / 2 sqrt(a t) - sqrt(t / tau)) - exp(m z) erfc(z / 2 sqrt(a t) + sqrt(t / tau))] / (2 k m); at z = 0: q erf(sqrt(t / tau)) / sqrt(k w)")


# ====================================================================== the head: observation and superposition
class Obs(dict):
    """Named arrays that add and scale: the temperature seen through a fixed set of read-outs."""

    def __add__(self, other):
        return Obs({k: v + other[k] for k, v in self.items()})

    def __rmul__(self, c):
        return Obs({k: c * v for k, v in self.items()})

    __mul__ = __rmul__


TRIP_SENSORS = ["back of the former, under the winding", "back of the former, on the axis", "in the former 1 mm behind the winding",
                "wire plane, between two turns", "front of the former, on the axis"]
MAG_SENSORS = ["back of the plate, centre", "back of the plate, corner", "front of the plate, centre", "side of the plate, pole end", "back of the plate, half way out"]


class Model:
    def __init__(self, weights_from=None, **kw):
        self.spec = spec(**kw)
        self.h = h = Head(self.spec)
        g = h.g
        s, z = self.spec, h.z
        rt = s.turn_radii
        self.trip_xyz = [(rt[2], 0.0, z["foil"] + 0.2 * MM), (0.0, 0.0, z["foil"] + 0.2 * MM), (rt[2], 0.0, z["wire0"] - 1.0 * MM),
                         (0.5 * (rt[1] + rt[2]), 0.0, -s.wire_centre), (0.0, 0.0, -s.cover - 0.2 * MM)]
        px, py = s.n_along * s.pitch / 2, s.n_across * s.pitch / 2
        zb = z["mag_back"] - s.tray_wall / 2
        corner = (px - 3 * MM, py - 3 * MM) if s.shape == "box" else (0.6 * px, 0.6 * py)      # the round plate has no corner
        self.mag_xyz = [(0.0, 0.0, zb), (corner[0], corner[1], zb), (0.0, 0.0, z["mag"] + 0.1 * MM), (px + s.tray_wall / 2, 0.0, 0.5 * (z["mag"] + z["mag_back"])),
                        (px / 2, py / 2, zb)]
        def rows(points):                                                        # one row of interpolation weights per sensor
            pw = [g.point_weights(p_) for p_ in points]
            return sparse.csr_matrix((np.concatenate([w for _, w in pw]), (np.repeat(np.arange(len(pw)), [len(i) for i, _ in pw]), np.concatenate([i for i, _ in pw]))),
                                     shape=(len(pw), g.n))

        self.trip_w, self.mag_w = rows(self.trip_xyz), rows(self.mag_xyz)
        self.board_idx = g.idx[h.board]
        k_front = int(np.nonzero(g.c[2] < z["mag"])[0][-1])                      # magnet layer next to the gradient board
        front_layer = np.zeros(g.shape, dtype=bool)
        front_layer[:, :, k_front] = True
        self.magfront_idx = g.idx[h.magnet & front_layer]
        self.coil_idx = g.idx[h.coil]
        self.resp = {}
        self.teff_w = None
        if weights_from is not None:                                             # same plate on the same grid: the field weights carry over
            if weights_from.h.g.shape != g.shape:
                raise ValueError("field weights can only be shared between models on the same grid")
            self.teff_w, self.cube_w, self.b_unit, self.grad_unit = weights_from.teff_w, weights_from.cube_w, weights_from.b_unit, weights_from.grad_unit

    def field_weights(self):
        """Per unknown: share of the on-axis field at each depth station that the cell's magnet slab makes (sums to 1 per depth)."""
        h, s = self.h, self.spec
        g = h.g
        kz = np.nonzero((g.c[2] > h.z["mag_back"]) & (g.c[2] < h.z["mag"]))[0]
        mags, owner = [], []
        for ci, (xc, yc, cm) in enumerate(h.cubes):
            for k in kz:
                for sx in (1, -1):
                    for sy in (1, -1):
                        mags.append(magpy.magnet.Cuboid(polarization=(-1.0, 0.0, 0.0), dimension=(s.cube, s.cube, g.d[2][k]), position=(sx * xc, sy * yc, g.c[2][k])))
                owner.append((ci, k))
        pts = [(0.0, 0.0, d) for d in DEPTHS] + [(0.0, 0.0, d + e) for d in DEPTHS for e in (-1e-4, 1e-4)]
        bx = np.array(magpy.getB(mags, pts))[..., 0].reshape(len(owner), 4, len(pts)).sum(axis=1)      # per slab, per point, for 1 T
        self.b_unit = bx[:, :4].sum(axis=0)
        grad = (bx[:, 5::2].sum(axis=0) - bx[:, 4::2].sum(axis=0)) / 2e-4
        self.grad_unit = grad
        w = np.zeros((4, g.n))
        cube_w = np.zeros((len(h.cubes), g.n))
        for (ci, k), row in zip(owner, bx[:, :4]):
            cells = h.cubes[ci][2].copy()
            sel = np.zeros(g.shape, dtype=bool)
            sel[:, :, k] = True
            ii = g.idx[cells & sel]
            vol = g.vol[cells & sel]
            w[:, ii] += np.outer(row / self.b_unit, vol / vol.sum())
        for ci, (_, _, cm) in enumerate(h.cubes):
            ii = g.idx[cm]
            cube_w[ci, ii] = g.vol[cm] / g.vol[cm].sum()
        self.teff_w, self.cube_w = sparse.csr_matrix(w), sparse.csr_matrix(cube_w)

    def see(self, u):
        h = self.h
        o = Obs(face=h.face(u), board=u[self.board_idx], magfront=u[self.magfront_idx], coil=np.array([u[self.coil_idx].max()]),
                magnet=np.array([h.magnet_mean(u)]), trip=self.trip_w @ u, msens=self.mag_w @ u,
                bands=np.array([h.band_mean(u, n) for n in ("Gx", "Gy")]) if h.bands else np.zeros(2))
        if self.teff_w is not None:
            o["teff"] = self.teff_w @ u
            o["cubes"] = self.cube_w @ u
        return o

    def steady(self, names):
        for n in names:
            if n not in self.resp:
                g = self.h.g
                self.resp[n] = self.see(g.steady(g.rhs[n]))
        return self.resp

    def base(self, t_room=T_ROOM):
        r = self.steady(["blood", "room"])
        return T_BLOOD * r["blood"] + t_room * r["room"]

    def state(self, p_wire=0.0, p_fe=P_FE, p_board=P_BOARD, p_foil=0.0, t_room=T_ROOM):
        r = self.steady(["blood", "room", "coil", "front-end", "board, even"] + (["foil"] if p_foil else []))
        o = self.base(t_room) + p_wire * r["coil"] + p_fe * r["front-end"] + p_board * r["board, even"]
        return o + p_foil * r["foil"] if p_foil else o

    def rf(self, p, split=False, **kw):
        """State with p watts of RF loss: all in the wire (the basis), or shared between wire, foil and tank card."""
        if not split:
            return self.state(p_wire=p, **kw)
        return self.state(p_wire=p * LOSS_SHARE["wire"], p_foil=p * LOSS_SHARE["foil"], p_fe=kw.pop("p_fe", P_FE) + p * LOSS_SHARE["tank"], **kw)

    def allowed(self, limit, split=False, **kw):
        """Average RF power at which the hottest face point is at limit (bisection; the face maximum is convex in the power)."""
        lo, hi = 0.0, 20.0
        if self.rf(0.0, split, **kw)["face"].max() >= limit:
            return 0.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if self.rf(mid, split, **kw)["face"].max() < limit else (lo, mid)
        return 0.5 * (lo + hi)


def fmax(o):
    return float(o["face"].max())


# ---------------------------------------------------------------------- V7 the earlier body-of-revolution model, V8 energy, V9 grid
say("V7 to V9: body of revolution, energy balance, grid")
REF_B04 = {fk: second("b04_heat", "B_basis_head", "steady_face_C_at_1W", name) for fk, name in ((0.2, "basis, plastic"), (2.0, "basis, cast 2"), (25.0, "basis, alumina"))}
rec.input("face at 1 W in the body-of-revolution model of the second verification, formers 0.2 / 2 / 25 W/m/K, C", REF_B04, f"{SECOND}/b04_heat/results.json, B_basis_head")
if not QUICK:
    for fk, fc in ((0.2, 1.5e6), (2.0, 2.0e6), (25.0, 3.4e6)):
        m = Model(shape="disc", front="solid", stack="muscle-like (panel)", former_k=fk, former_cap=fc, foil_bond=False, fe_gap=0.0057)
        v = fmax(m.state(p_wire=1.0, p_fe=0.6, p_board=0.1))
        rec.validate(f"head as a body of revolution, former {fk:g} W/m/K, face at 1 W (C)", v, REF_B04[fk], 0.3,
                     "independent finite-volume model in (r, z) of the second verification, safety report 4.5 (head of the basis; 1 W in the wire, 0.6 and 0.1 W in the boards)",
                     relative=False)
        say(f"  disc, former {fk}: {v:.2f} C against {REF_B04[fk]:.2f}")
else:
    rec.note("quick run: the comparison with the body-of-revolution model of the safety report and the grid study are left out")

PRIMARY = dict(front="hollow", stack="skin 2 mm, fat 5 mm, muscle", former_k=b["coil_former_conductivity_min_W_per_m_K"])
prim = Model(**PRIMARY)
prim.field_weights()
g0 = prim.h.g
say(f"  primary model: grid {g0.shape}, {g0.n} unknowns")
rec.output("grid_cells", list(g0.shape))
rec.output("unknowns", g0.n)
# V8 energy balance of the primary model at the limits of the basis
u_full = g0.steady(T_BLOOD * g0.rhs["blood"] + T_ROOM * g0.rhs["room"] + P_RF * g0.rhs["coil"] + P_FE * g0.rhs["front-end"] + P_BOARD * g0.rhs["board, even"])
out_room = g0.film_flow(u_full, "room", T_ROOM)
out_core = g0.film_flow(u_full, "blood", T_BLOOD)
out_perf = 4.0 * float(((g0.perf * g0.vol)[g0.live] * (u_full - T_BLOOD)).sum())
rec.validate("energy balance of the head model: heat out through films and blood over heat in", (out_room + out_core + out_perf) / P_HEAD_BUDGET, 1.0, 1e-6,
             "conservation")
rec.output("heat_paths_at_the_basis_limits_W", {"to the room (housing and free skin)": out_room, "to the blood": out_perf, "to the body core": out_core})
# V9 grid: face rise per watt of coil power on a coarser and on a finer grid (the finer model is kept for the grid check of the faults)
fine = None
if not QUICK:
    rises = {}
    for rf_ in sorted({0.5, REFINE, 1.0}):
        m = prim if rf_ == REFINE else Model(refine=rf_, **PRIMARY)
        rises[rf_] = float(m.steady(["coil"])["coil"]["face"].max())
        say(f"  refine {rf_}: {m.h.g.n} unknowns, face rise {rises[rf_]:.4f} K/W")
        if rf_ == 1.0 and m is not prim:
            fine = m
    rec.validate(f"grid: face rise per watt on the study grid (factor {REFINE:g}) against the finest grid (factor 1)", rises[REFINE], rises[1.0], 1e-2, "grid convergence")
    rec.output("grid_study_face_rise_K_per_W", {f"refine {k:g}": v for k, v in rises.items()})


# ====================================================================== S steady states
say("S steady states")
K_BASIS = b["coil_former_conductivity_min_W_per_m_K"]
FORMER_CAP = {0.2: 1.5e6, 20.0: 3.0e6}                                     # plastic and a highly filled compound; 2.0e6 J/m3/K for the cast compounds between


def former_name(fk):
    return f"former {fk:g} W/m/K"


FORMER_KS = sorted({0.2, 1.0, 5.0, 20.0, K_BASIS}) if not QUICK else sorted({0.2, 20.0, K_BASIS})
FRONTS = ("hollow", "solid")
BAYS = {"still air": dict(bay="still"), "radiating bay": dict(bay="radiating")}
S_ = {}
models = {}


def case(front, bay="still air"):
    """Name of a requirement case: housing front and what the air inside the housing does, with the former of the basis."""
    return f"{front} front, {bay}"


K_HOLLOW, K_SOLID = case("hollow"), case("solid")
CASES = [case(f, bay) for bay in BAYS for f in FRONTS]
K_COMPOUND_FRONT = "front cast in the former compound over the whole face, still air"
worst_res = [0.0]


def release(m, keep=False):
    """Note the solver residual of a model; unless it is needed for the transients, free its grid and matrices (the steady responses stay)."""
    worst_res[0] = max(worst_res[0], m.h.g.worst_residual)
    m.h.g.forget_factors()
    if not keep:
        m.h = None


def steady_row(m, **kw):
    e = m.rf(0.0, **kw)
    one = m.rf(P_RF, **kw)
    return {"face_idle_C": fmax(m.base(kw.get("t_room", T_ROOM))), "face_electronics_only_C": fmax(e), "face_at_rf_limit_C": fmax(one),
            "face_at_rf_limit_loss_shared_C": fmax(m.rf(P_RF, True, **kw)), "rise_per_W_in_the_wire_K": float(m.resp["coil"]["face"].max()),
            "allowed_W_for_41C": m.allowed(T_LIMIT, **kw), "allowed_W_for_41C_loss_shared": m.allowed(T_LIMIT, True, **kw),
            "allowed_W_for_43C": m.allowed(T_NEVER, **kw), "magnet_mean_C": float(one["magnet"][0]), "wire_C": float(one["coil"][0]),
            "trip_sensor_minus_face_K": {n: float(one["trip"][i] - fmax(one)) for i, n in enumerate(TRIP_SENSORS)}}


# the four requirement cases (kept for the transients) and the formers
for name in CASES:
    front, bay = name.split(" front, ")
    m = prim if name == K_HOLLOW else Model(weights_from=prim, **{**PRIMARY, "front": front, **BAYS[bay]})
    models[name] = m
    S_[name] = steady_row(m)
    say(f"  {name:32s} face at {P_RF} W {S_[name]['face_at_rf_limit_C']:.2f} C, allowed for 41 C {S_[name]['allowed_W_for_41C']:.2f} W "
        f"(loss shared {S_[name]['allowed_W_for_41C_loss_shared']:.2f} W)")
solid = models[K_SOLID]
formers = {}
for front in FRONTS:
    for fk in FORMER_KS:
        key = f"{front} front, {former_name(fk)}"
        if fk == K_BASIS:
            formers[key] = S_[case(front)]
            continue
        m = Model(front=front, stack=PRIMARY["stack"], former_k=fk, former_cap=FORMER_CAP.get(fk, 2.0e6))
        formers[key] = steady_row(m)
        models[key] = m
        release(m, keep=(front == "hollow" and fk in (0.2, 20.0) and not QUICK))
        say(f"  {key:32s} face at {P_RF} W {formers[key]['face_at_rf_limit_C']:.2f} C, allowed for 41 C {formers[key]['allowed_W_for_41C']:.2f} W")
STEP_KEYS = [k for k in CASES if k != K_HOLLOW] + ([] if QUICK else [f"hollow front, {former_name(fk)}" for fk in (0.2, 20.0) if fk != K_BASIS])

# what moves the result: tissue, room, electronics, and what the basis does not fix (front fill, surfaces of the bay)
sens = {}
P_FE_NO_BIAS = P_FE - P_BIAS
rec.input("front-end dissipation without diode bias, W", P_FE_NO_BIAS, "E: the bias belongs to a switched capacitor bank, which the first build does not have")
gap_map = models[case("hollow", "radiating bay")].h.g.gap
gaps_mm = np.unique(np.round(gap_map[np.isfinite(gap_map)] * 1e3, 1))
ra_len = float(np.nanmax(gap_map))
rayleigh = 9.81 / T_BAY_MEAN * 5.0 * ra_len**3 / (1.6e-5 * 2.25e-5)
rec.output("radiating_bay", {"gaps_found_mm": gaps_mm.tolist(), "largest_gap_mm_the_depth_of_the_bay_behind_the_tray": ra_len * 1e3,
                             "film_between_two_walls_of_emissivity_0.9_W_per_m2_K": H_BLACK / (2 / 0.9 - 1),
                             "conduction_across_the_largest_gap_W_per_m2_K": MATERIALS["air"]["k"] / ra_len,
                             "rayleigh_number_of_the_largest_gap_for_5_K": rayleigh, "onset_of_convection_between_horizontal_plates": 1708.0})
variants = [("tissue: " + st, dict(stack=st), {}) for st in STACKS if st != PRIMARY["stack"]]
extra = {"hollow": [("radiating bay, bare metal can on the front-end board", dict(bay="radiating", emissivity={**EMISSIVITY, "front-end": E_BARE_CAN}), {}),
                    ("radiating bay, foil painted as well", dict(bay="radiating", emissivity={**EMISSIVITY, "foil": 0.9}), {}),
                    (f"one conductivity of {K_BAY_SECOND:g} W/m/K for all air of the bay (earlier models)", dict(bay_k=K_BAY_SECOND), {})],
         "solid": [("radiating bay, bare metal can on the front-end board", dict(bay="radiating", emissivity={**EMISSIVITY, "front-end": E_BARE_CAN}), {}),
                   (f"one conductivity of {K_BAY_SECOND:g} W/m/K for all air of the bay (earlier models)", dict(bay_k=K_BAY_SECOND), {}),
                   ("front cast in the former compound over the whole face", dict(front_k=K_BASIS), {}),
                   ("front in the former compound over the whole face, radiating bay", dict(front_k=K_BASIS, bay="radiating"), {}),
                   ("front in the former compound over the board outline only", dict(front_k=K_BASIS, front_extent="board"), {}),
                   ("front in the former compound over the board outline only, radiating bay", dict(front_k=K_BASIS, front_extent="board", bay="radiating"), {})]}
if QUICK:
    variants, extra = variants[:1], {"hollow": [], "solid": extra["solid"][2:3]}
compound = None
for front in FRONTS:
    base_m, rad_m = models[case(front)], models[case(front, "radiating bay")]
    sens[f"{front}: baseline (still air in the bay)"] = steady_row(base_m)
    sens[f"{front}: radiating bay, plastic surfaces and a painted can"] = steady_row(rad_m)
    sens[f"{front}: room 20 C"] = steady_row(base_m, t_room=20.0)
    sens[f"{front}: room 30 C"] = steady_row(base_m, t_room=30.0)
    sens[f"{front}: no diode bias ({P_OTHER - P_BIAS:.2f} W outside the coil)"] = steady_row(base_m, p_fe=P_FE_NO_BIAS)
    sens[f"{front}: radiating bay, no diode bias"] = steady_row(rad_m, p_fe=P_FE_NO_BIAS)
    for label, kw, ekw in variants + extra[front]:
        is_compound = label == "front cast in the former compound over the whole face"
        m = Model(weights_from=prim, **{**PRIMARY, "front": front, **kw})
        sens[f"{front}: {label}"] = steady_row(m, **ekw)
        if "fat 15" in label:
            sens[f"{front}: fat 15 mm and room 30 C"] = steady_row(m, t_room=30.0)
        if "compound" in label and "radiating" in label:
            sens[f"{front}: {label}, no diode bias"] = steady_row(m, p_fe=P_FE_NO_BIAS)
        if is_compound:
            compound = models[K_COMPOUND_FRONT] = m
            S_[K_COMPOUND_FRONT] = sens[f"{front}: {label}"]
        release(m, keep=is_compound)
        say(f"  {front}: {label:64s} {sens[f'{front}: {label}']['face_at_rf_limit_C']:.2f} C, {sens[f'{front}: {label}']['allowed_W_for_41C']:.2f} W")
sens = {k: {kk: v[kk] for kk in ("face_at_rf_limit_C", "allowed_W_for_41C", "allowed_W_for_41C_loss_shared", "allowed_W_for_43C")} for k, v in sens.items()}
rec.output("steady_requirement_cases", S_)
rec.output("steady_formers_and_fronts_still_air", formers)
rec.output("steady_sensitivities_former_of_the_basis", sens)
allowed_all = [v["allowed_W_for_41C"] for v in sens.values()]
rec.output("allowed_rf_power_for_41C_range_W", [min(allowed_all), max(allowed_all)])
rec.output("face_at_protocol_powers_C", {name: [fmax(models[name].rf(p_)) for p_ in P_PROTOCOL] for name in CASES})
p25 = {name: fmax(models[name].state(p_wire=P_RF, p_fe=P_FE + (P_HEAD_MAX - P_HEAD_BUDGET))) for name in CASES}
rec.output("face_with_the_largest_head_dissipation_the_basis_allows_C", p25)


def budget_scale(m):
    """Factor on the whole budget of the basis (RF, front end and board in their proportions) at which the face is at its limit."""
    lo, hi = 0.0, 20.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if fmax(m.state(p_wire=mid * P_RF, p_fe=mid * P_FE, p_board=mid * P_BOARD)) < T_LIMIT else (lo, mid)
    return 0.5 * (lo + hi)


total_allowed = {name: P_HEAD_BUDGET * budget_scale(models[name]) for name in CASES}
rec.output("head_dissipation_that_holds_41C_shared_as_in_the_budget_W", total_allowed)


# ====================================================================== T, F transients
say("T transients")


def march(m, problems, lad):
    """Returns times and, per problem, the list of read-outs at those times (first entry t = 0)."""
    series = [[] for _ in problems]
    times = [0.0] + [t for t, _ in lad]
    m.h.g.transient(problems, lad, lambda i, u, t: series[i].append(m.see(u)))
    return np.array(times), [Obs({k: np.array([o[k] for o in s]) for k in s[0]}) for s in series]


def at(times, ser, t, keys=None):
    """Read-outs at the times t (array) by linear interpolation; zero before t = 0."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    j = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    w = np.clip((t - times[j]) / (times[j + 1] - times[j]), 0.0, 1.0)
    out = Obs()
    for k, v in ser.items():
        if keys and k not in keys:
            continue
        val = v[j] * (1 - w)[:, None] + v[j + 1] * w[:, None]
        val[t <= 0] = 0.0
        out[k] = val
    return out


def crossing(t, y, level):
    """First time y reaches level (linear interpolation), or None."""
    above = np.nonzero(y >= level)[0]
    if len(above) == 0:
        return None
    i = above[0]
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (t[i] - t[i - 1]))


T_END = 2 * 3600.0
LONG = ladder(1.0, T_END)
SHORT = ladder(0.01, 130.0 if QUICK else 400.0)
gp = prim.h.g
# a cold head (room temperature) put on skin that was free until then
col = FV3D([0.0, 1.0], [0.0, 1.0], gp.zl[gp.zl >= -1e-12])
z0 = 0.0
for z1, name in STACKS[PRIMARY["stack"]]:
    z1 = 1.0 if z1 is None else z1 * MM
    col.paint((col.Z > z0) & (col.Z < z1), name="tissue", **TISSUES[name])
    z0 = z1
col.film(np.ones(col.shape, dtype=bool), 2, -1, 8.0, "room")
col.film(np.ones(col.shape, dtype=bool), 2, +1, None, "blood")
col.assemble()
free = col.steady(T_BLOOD * col.rhs["blood"] + T_ROOM * col.rhs["room"])
rec.output("free_skin_temperature_C", float(1.5 * free[0] - 0.5 * free[1]))


def drivers(m):
    """Right-hand sides of a model: boundaries (blood and room), the electronics of the budget, and the cold start."""
    g = m.h.g
    init = np.full(g.shape, T_ROOM)
    init[:, :, g.c[2] > 0] = free[None, None, :]
    return T_BLOOD * g.rhs["blood"] + T_ROOM * g.rhs["room"], P_FE * g.rhs["front-end"] + P_BOARD * g.rhs["board, even"], init[g.live]


f_bc, f_elec, u_cold0 = drivers(prim)
tl, (r_coil, r_elec, cold) = march(prim, [(gp.rhs["coil"], None), (f_elec, None), (f_bc, u_cold0)], LONG)
say(f"  primary long ladder done ({len(tl)} times, {gp.iterations} CG iterations so far)")
ts, (s_coil, s_gx, s_gy) = march(prim, [(gp.rhs["coil"], None), (gp.rhs["Gx tracks"], None), (gp.rhs["Gy tracks"], None)], SHORT)
say("  primary short ladder done")
steps = {K_HOLLOW: (tl, r_coil)}
cold_on = {K_HOLLOW: Obs({k: cold[k] + r_elec[k] for k in cold})}       # a cold head put on skin with its electronics on, no RF
MAG_FRONTS = [K_HOLLOW] if QUICK else [K_HOLLOW, K_SOLID, K_COMPOUND_FRONT]
for key in STEP_KEYS + [k for k in MAG_FRONTS if k not in STEP_KEYS and k != K_HOLLOW]:
    m = models[key]
    problems = [(m.h.g.rhs["coil"], None)]
    if key in MAG_FRONTS:
        fb, fe_, uc = drivers(m)
        problems.append((fb + fe_, uc))
    t_, out = march(m, problems, LONG)
    steps[key] = (t_, out[0])
    if key in MAG_FRONTS:
        cold_on[key] = out[1]
    say(f"  step response of '{key}' done")

# ---- T1 the RF limit switched on in a head that sits in equilibrium on skin with its electronics on
T1 = {}
marks = [60.0, 600.0, 1800.0, 3600.0, 7200.0]
for key, (t_, rc_) in steps.items():
    m = models[key]
    eq = m.rf(0.0)
    face_t = (eq["face"][None, :] + P_RF * rc_["face"]).max(axis=1)
    t41, t43 = crossing(t_, face_t, T_LIMIT), crossing(t_, face_t, T_NEVER)
    steady_c = fmax(m.rf(P_RF))
    T1[key] = {"face_C_at_1_10_30_60_120_min": [float(np.interp(x, t_, face_t)) for x in marks], "seconds_to_41C": t41, "seconds_to_43C": t43,
               "face_at_the_end_of_the_run_C": float(face_t[-1]), "steady_C": steady_c, "curve": [t_.tolist(), face_t.tolist()]}
    say(f"  {key:36s} 41 C after {t41 if t41 is None else round(t41)} s; at 30 min {T1[key]['face_C_at_1_10_30_60_120_min'][2]:.2f} C")
rec.output("switch_on_of_the_rf_limit_in_a_seated_head", {k: {kk: vv for kk, vv in v.items() if kk != "curve"} for k, v in T1.items()})

# ---- F1 transmitter stuck at peak power, starting from the hottest state that normal use allows
say("F faults")
F = {}
te = np.concatenate([np.linspace(0.0, 5.0, 501), np.linspace(5.05, 120.0, 1150)])
ts_s, (s_coil_solid,) = march(solid, [(solid.h.g.rhs["coil"], None)], SHORT)
F["transmitter stuck at peak power"] = {}
rf_cases = {}
TRIP_LEVELS = (("trip at its nominal value", T_TRIP), ("trip at its upper tolerance", T_TRIP + TRIP_TOL))


def rf_fault(start, p_start, tt, ser, t_off, keys=None, rs=None):
    """Read-outs over te for the transmitter at P_PEAK from t = 0 to t_off, then no RF at all, from the steady state `start` at p_start watts of RF."""
    rs = at(tt, ser, te, keys) if rs is None else rs
    after = at(tt, ser, te - t_off, keys)
    return Obs({k: start[k][None, :] + (P_PEAK - p_start) * rs[k] - P_PEAK * after[k] for k in after})


def trip_table(start, p_start, tt, ser, rs):
    """For every sensor position and both trip levels: when the trip acts in a stuck transmitter and how hot the face then gets."""
    out = {}
    for i, name in enumerate(TRIP_SENSORS):
        sens_t = start["trip"][i] + (P_PEAK - p_start) * rs["trip"][:, i]
        for label, level in TRIP_LEVELS:
            t_trip = crossing(te, sens_t, level)
            if t_trip is None:
                out[f"{name}; {label}"] = {"trip_after_s": None, "face_peak_C": None, "sensor_reads_at_start_C": float(sens_t[0])}
                continue
            o = rf_fault(start, p_start, tt, ser, t_trip, rs=rs)
            out[f"{name}; {label}"] = {"trip_after_s": t_trip, "face_peak_C": float(o["face"].max()), "wire_peak_C": float(o["coil"].max()),
                                       "sensor_reads_at_start_C": float(sens_t[0]), "already_above_the_trip_level_at_the_start": bool(sens_t[0] >= level)}
    return out


for key, m, tt, ser in ((K_HOLLOW, prim, ts, s_coil), (K_SOLID, solid, ts_s, s_coil_solid)):
    p_start = min(max(P_PROTOCOL), S_[key]["allowed_W_for_41C"])
    start = m.rf(p_start)
    rs = at(tt, ser, te)
    rows = {}
    for t_off in (0.1, 0.3, 1.0):
        o = rf_fault(start, p_start, tt, ser, t_off, rs=rs)
        face_t = o["face"].max(axis=1)
        rows[f"cut after {t_off} s"] = {"face_peak_C": float(face_t.max()), "face_rise_K": float(face_t.max() - fmax(start)),
                                        "seconds_above_43C": float(trapezoid((face_t > T_NEVER).astype(float), te)),
                                        "wire_peak_C": float(o["coil"].max()), "energy_J": P_PEAK * t_off}
    never = start["face"][None, :] + (P_PEAK - p_start) * rs["face"]
    rows["not cut"] = {"seconds_to_43C": crossing(te, never.max(axis=1), T_NEVER)}
    lo, hi = 0.0, 5.0                                       # longest stuck pulse that keeps the face at or below 43 C
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if rf_fault(start, p_start, tt, ser, mid, ("face",))["face"].max() < T_NEVER else (lo, mid)
    rows["longest stuck pulse that keeps 43 C"] = {"seconds": lo, "energy_J": lo * P_PEAK}
    trip_rows = trip_table(start, p_start, tt, ser, rs)
    # the same trip from cooler states of normal use: a sensor that reads above the face is not yet over the trip level there
    cooler = {}
    for label, p0 in (("head idle on skin, electronics on", 0.0), (f"{DEPTHS[1] * 1e3:g} mm protocol ({P_PROTOCOL[1]:g} W)", P_PROTOCOL[1])):
        st0 = m.rf(p0)
        cooler[label] = {"face_at_start_C": fmax(st0), **{k: v for k, v in trip_table(st0, p0, tt, ser, rs).items() if "upper tolerance" in k}}
    F["transmitter stuck at peak power"][key] = {"start": f"steady state at {p_start:.2f} W of RF, face {fmax(start):.2f} C", "peak_W": P_PEAK, "fixed cut-off": rows,
                                                 "ended by the face-temperature trip alone": trip_rows, "ended by the trip alone, from cooler states": cooler}
    rf_cases[key] = dict(rows=rows, trip_rows=trip_rows, start=start, p_start=p_start, cooler=cooler)
    say(f"  {key}: RF stuck 1 s from {fmax(start):.2f} C: face {rows['cut after 1.0 s']['face_peak_C']:.2f} C; 43 C kept up to "
        f"{rows['longest stuck pulse that keeps 43 C']['energy_J']:.0f} J")
rows, trip_rows, start, p_start0 = (rf_cases[K_HOLLOW][k] for k in ("rows", "trip_rows", "start", "p_start"))

# V10 the superposition of unit step responses against one direct run of the same fault: transmitter at peak power for 1 s, then off
u0 = gp.steady(f_bc + f_elec + p_start0 * gp.rhs["coil"])
on = [(t, 2) for t in (0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.5, 0.75, 1.0)]
off = [(t, 2) for t in (0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 9.0, 13.0, 20.0)]
(u1,) = gp.transient([(f_bc + f_elec + P_PEAK * gp.rhs["coil"], u0)], on, lambda i, u, t: None)
direct = {}
gp.transient([(f_bc + f_elec, u1)], off, lambda i, u, t: direct.__setitem__(1.0 + t, prim.h.face_max(u)))
sup = rf_fault(start, p_start0, ts, s_coil, 1.0, ("face",))["face"].max(axis=1)
t_dir = np.array(sorted(direct))
rise_direct = max(direct.values()) - fmax(start)
rise_sup = float(np.interp(t_dir, te, sup).max() - fmax(start))
rec.validate("fault by superposition of step responses against a direct run: rise of the face after the transmitter was stuck for 1 s (K)", rise_sup, rise_direct, 2e-2,
             "the same model marched through the fault itself (peak power for 1 s from the steady start, then no RF), compared at the same times")
F["transmitter stuck at peak power"]["direct run of the 1 s fault, hollow front: face rise K (direct, superposition)"] = [rise_direct, rise_sup]

# ---- F2 a gradient channel stuck at the hardware current limit
track_len = {}
for name, (x0, x1, y0, y1), n_sec in (("Gx", EXTRA["grad_x_section"], 2), ("Gy", EXTRA["grad_y_section"], 4)):
    a, c = x1 - x0, y1 - y0
    track_len[name] = n_sec * sum(2 * ((a - 2 * i * GRAD["pitch"]) + (c - 2 * i * GRAD["pitch"])) for i in range(GRAD["turns"]))
r_grad = {k: GRAD["rho_cu"] * v / (GRAD["track"][0] * GRAD["track"][1]) for k, v in track_len.items()}
for k in ("Gx", "Gy"):
    rec.validate(f"resistance of the {k} winding from its track length (ohm)", r_grad[k], second("b06_gradient", "B_electrical", k, "resistance_at_20_C_ohm"), 5e-3,
                 f"{SECOND}/b06_gradient/results.json (independent segment model of the second verification)")


def gradient_fault(m_start, tt, ser_by_name, amps_list):
    """A gradient channel held at a current from the state m_start: when face, board and magnet pass their limits."""
    out = {}
    for ib, (name, ser) in enumerate(ser_by_name.items()):
        for amps in amps_list:
            p_g = amps**2 * r_grad[name]
            o = Obs({k: m_start[k][None, :] + p_g * v for k, v in at(tt, ser, te).items()})
            face_t, board_t, mag_t, band_t = o["face"].max(axis=1), o["board"].max(axis=1), o["magfront"].max(axis=1), o["bands"][:, ib]
            row = {"power_W": p_g, "face_41C_after_s": crossing(te, face_t, T_LIMIT), "face_43C_after_s": crossing(te, face_t, T_NEVER),
                   "board_hottest_cell_100C_after_s": crossing(te, board_t, 100.0), "board_mean_of_the_track_bundle_100C_after_s": crossing(te, band_t, 100.0),
                   "magnet_face_80C_after_s": crossing(te, mag_t, N52_MAX_C), "face_after_60_s_C": float(np.interp(60.0, te, face_t)),
                   "ended by a trip that also cuts the gradients": {}}
            for i, sname in enumerate(TRIP_SENSORS):
                t_trip = crossing(tt, m_start["trip"][i] + p_g * ser["trip"][:, i], T_TRIP + TRIP_TOL)
                if t_trip is None:
                    row["ended by a trip that also cuts the gradients"][sname] = {"trip_after_s": None}
                    continue
                off_ = at(tt, ser, te - t_trip)
                row["ended by a trip that also cuts the gradients"][sname] = {"trip_after_s": t_trip, "face_peak_C": float((o["face"] - p_g * off_["face"]).max()),
                                                                             "board_peak_C": float((o["board"] - p_g * off_["board"]).max())}
            out[f"{name} at {amps:g} A"] = row
    return out


gfault = gradient_fault(start, ts, {"Gx": s_gx, "Gy": s_gy}, (I_GRAD_LIMIT, b["grad_current_operating_max_A"]))
for name in ("Gx", "Gy"):
    say(f"  {name} at {I_GRAD_LIMIT:g} A: {gfault[f'{name} at {I_GRAD_LIMIT:g} A']['power_W']:.0f} W, face 43 C after "
        f"{gfault[f'{name} at {I_GRAD_LIMIT:g} A']['face_43C_after_s']} s")
F["gradient channel stuck"] = gfault

# V11 the faults on the finest grid: pulse response of the face, and the times of the gradient fault
if fine is not None:
    gf = fine.h.g
    SHORT_FINE = ladder(0.01, 130.0)
    tf_, (f_coil, f_gx, f_gy) = march(fine, [(gf.rhs["coil"], None), (gf.rhs["Gx tracks"], None), (gf.rhs["Gy tracks"], None)], SHORT_FINE)
    tp = np.linspace(0.0, 20.0, 2001)

    def pulse_peak(tt, ser):
        """Largest rise of the face after one second at peak power, from a uniform start (the response of the grid alone)."""
        return float(P_PEAK * (at(tt, ser, tp, ("face",))["face"] - at(tt, ser, tp - 1.0, ("face",))["face"]).max())

    rec.validate("grid: rise of the face after the transmitter was stuck for 1 s, study grid against the finest grid (K)", pulse_peak(ts, s_coil), pulse_peak(tf_, f_coil),
                 3e-2, "grid convergence of the fault")
    gfine = gradient_fault(fine.rf(p_start0), tf_, {"Gx": f_gx, "Gy": f_gy}, (I_GRAD_LIMIT,))
    conv = {}
    for name in ("Gx", "Gy"):
        key = f"{name} at {I_GRAD_LIMIT:g} A"
        conv[key] = {q: [gfault[key][q], gfine[key][q]] for q in ("face_43C_after_s", "board_hottest_cell_100C_after_s", "board_mean_of_the_track_bundle_100C_after_s")}
        rec.validate(f"grid: time for the face to reach 43 C with {name} held at {I_GRAD_LIMIT:g} A, study grid against the finest grid (s)", gfault[key]["face_43C_after_s"],
                     gfine[key]["face_43C_after_s"], 5e-2, "grid convergence of the fault")
    F["gradient channel stuck, study grid and finest grid"] = conv
    say(f"  finest grid: pulse rise {pulse_peak(tf_, f_coil):.2f} K against {pulse_peak(ts, s_coil):.2f} K; {conv}")
    release(fine)
# largest steady gradient power and r.m.s. current that keep the face at 43 C on top of the hottest normal state
gss = prim.steady(["Gx tracks", "Gy tracks"])
grms = {}
for name in ("Gx", "Gy"):
    lo, hi = 0.0, 50.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if (start["face"] + mid * gss[f"{name} tracks"]["face"]).max() < T_NEVER else (lo, mid)
    grms[name] = {"steady_power_for_43C_W": lo, "rms_current_A": math.sqrt(lo / r_grad[name])}
F["gradient r.m.s. current that keeps the face at 43 C in steady state, on top of the hottest normal state"] = grms
rec.output("faults", F)

# ---- trip sensor in slow heating: what it reads when the face is at its limit, and what the trip allows
slow = {}


def power_at(m, i, level):
    """RF power at which sensor i reads `level` in steady state (0 if it already reads more with no RF)."""
    lo, hi = 0.0, 20.0
    if m.rf(0.0)["trip"][i] >= level:
        return 0.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if m.rf(mid)["trip"][i] < level else (lo, mid)
    return lo


for key in CASES:
    m = models[key]
    o41 = m.rf(S_[key]["allowed_W_for_41C"])
    row = {}
    for i, name in enumerate(TRIP_SENSORS):
        p_hi, p_nom, p_lo = (power_at(m, i, lv) for lv in (T_TRIP + TRIP_TOL, T_TRIP, T_TRIP - TRIP_TOL))
        row[name] = {"reads_when_the_face_is_at_its_limit_C": float(o41["trip"][i]),
                     "face_when_it_reads_the_upper_trip_tolerance_C": fmax(m.rf(p_hi)), "face_when_it_reads_the_nominal_trip_value_C": fmax(m.rf(p_nom)),
                     "rf_power_at_which_a_trip_at_its_lower_tolerance_acts_W": p_lo,
                     "trip_value_at_this_sensor_that_acts_with_the_face_at_its_limit_C": float(o41["trip"][i])}
    slow[key] = row
rec.output("trip_sensor_in_slow_heating", slow)


# ====================================================================== M magnet
say("M magnet")
br = b["plate_remanence_T"]
b_axis = prim.b_unit * br
for d, bm, bb in zip(DEPTHS, b_axis, b["plate_b0_on_axis_T"]):
    rec.validate(f"field of the 64 cubes on the axis at {d * 1e3:g} mm (T)", float(bm), bb, 2e-3, "plate_b0_on_axis_T of the basis (chief check c1)")
grad_axis = prim.grad_unit * br
dz_per_K = ALPHA_BR * b_axis / np.abs(grad_axis)                       # m per K: the slice moves towards the magnet as it warms
hz_per_K = ALPHA_BR * np.array(LARMOR)
i10 = int(np.argmin(np.abs(np.array(DEPTHS) - 0.010)))
rec.validate("slice depth per kelvin of magnet temperature at the 10 mm station (m/K)", float(abs(dz_per_K[i10])), DZ_BASIS, 2e-2,
             "the value the basis quotes with REQ-PLT-009 (E from the chief's check c1): temperature coefficient times field over gradient")
M_ = {"gradient_on_axis_T_per_m": grad_axis.tolist(), "depth_shift_mm_per_K": (dz_per_K * 1e3).tolist(), "larmor_shift_Hz_per_K": hz_per_K.tolist()}
RESOLUTIONS = sorted({SENSOR_RES, 0.25, 0.1, 0.05}, reverse=True)       # the requirement asks for its value "or better"


def table_error(o, sensor, res, minutes, kelvin):
    """Largest slice-depth error (m) when the frequency table follows one sensor: reading quantised to res,
    table renewed every `minutes` or when the reading has moved by `kelvin`; fine time grid."""
    tf = np.arange(0.0, tl[-1], 5.0)
    sens_t = np.interp(tf, tl, o["msens"][:, sensor])
    reading = np.round(sens_t / res) * res
    table = np.empty_like(tf)
    last_t, last_v = -1e9, None
    for i, t in enumerate(tf):
        if last_v is None or t - last_t >= minutes * 60.0 or abs(reading[i] - last_v) >= kelvin - 1e-12:
            last_t, last_v = t, reading[i]
        table[i] = last_v
    err = 0.0
    for j in range(4):
        teff = np.interp(tf, tl, o["teff"][:, j])
        err = max(err, float(np.abs(dz_per_K[j] * (teff - table)).max()))
    return err


mag = {}
for key in MAG_FRONTS:
    m = models[key]
    r_c = steps[key][1]
    eq = m.rf(0.0)
    scen = {"cold head on skin, electronics on, no RF": cold_on[key], f"cold head on skin, RF at {P_RF:g} W": Obs({k: cold_on[key][k] + P_RF * r_c[k] for k in r_c}),
            f"seated head, RF at {P_RF:g} W switched on": Obs({k: eq[k][None, :] + P_RF * r_c[k] for k in r_c})}
    mrow = {}
    for label, o in scen.items():
        mean = o["magnet"][:, 0]
        rate = np.diff(mean) / np.diff(tl) * 60.0
        teff = o["teff"]
        cubes = o["cubes"]
        spread = cubes.max(axis=1) - cubes.min(axis=1)
        i30 = int(np.argmin(np.abs(tl - 1800.0)))
        mrow[label] = {"magnet_mean_C_at_0_10_30_120_min": [float(np.interp(x, tl, mean)) for x in (0.0, 600.0, 1800.0, 7200.0)],
                       "largest_warming_rate_K_per_min": float(rate.max()), "largest_rate_after_the_first_minute_K_per_min": float(rate[tl[1:] > 60.0].max()),
                       "largest_difference_between_cubes_K": float(spread.max()), "difference_between_cubes_at_30_min_K": float(spread[i30]),
                       "effective_minus_mean_temperature_K_largest": [float(np.abs(teff[:, j] - mean).max()) for j in range(4)],
                       "larmor_drift_in_30_min_Hz": [float(hz_per_K[j] * (teff[i30, j] - teff[0, j])) for j in range(4)],
                       "depth_drift_in_30_min_mm": [float(dz_per_K[j] * (teff[i30, j] - teff[0, j]) * 1e3) for j in range(4)],
                       "cube_temperatures_at_30_min_C": cubes[i30].reshape(4, 4).tolist()}
    tab = {}
    for i, name in enumerate(MAG_SENSORS):
        tab[name] = {"largest_sensor_minus_effective_temperature_K": {label: float(np.abs(o["msens"][:, i][:, None] - o["teff"]).max()) for label, o in scen.items()},
                     "largest_depth_error_mm_with_the_table_of_the_basis": {label: table_error(o, i, SENSOR_RES, TABLE_MIN, TABLE_K) * 1e3 for label, o in scen.items()},
                     "largest_depth_error_mm_over_the_resolutions_the_requirement_allows": max(table_error(o, i, res, TABLE_MIN, TABLE_K) for o in scen.values()
                                                                                             for res in RESOLUTIONS) * 1e3,
                     "largest_depth_error_mm_ideal_sensor_and_table": {label: table_error(o, i, 1e-6, 1e-6, 1e-6) * 1e3 for label, o in scen.items()}}
    best = min(MAG_SENSORS, key=lambda n: tab[n]["largest_depth_error_mm_over_the_resolutions_the_requirement_allows"])
    ib = MAG_SENSORS.index(best)
    grid_tab = {}
    for res in RESOLUTIONS:
        for minutes, kelvin in ((TABLE_MIN, TABLE_K), (TABLE_MIN / 2, TABLE_K / 2), (TABLE_MIN / 4, TABLE_K / 5)):
            grid_tab[f"resolution {res:g} K, table every {minutes:g} min or {kelvin:g} K"] = max(table_error(o, ib, res, minutes, kelvin) for o in scen.values()) * 1e3
    mag[key] = {"scenarios": mrow, "sensor_positions": tab, "best_sensor_position": best, "depth_error_mm_at_the_best_position_for_other_tables": grid_tab,
                "scen": scen}
    say(f"  {key}: best magnet sensor: {best}; depth error {tab[best]['largest_depth_error_mm_over_the_resolutions_the_requirement_allows']:.3f} mm; "
        f"worst position {max(v['largest_depth_error_mm_over_the_resolutions_the_requirement_allows'] for v in tab.values()):.3f} mm")
M_["by_housing_front"] = {k: {kk: vv for kk, vv in v.items() if kk != "scen"} for k, v in mag.items()}
rec.output("magnet", M_)
scen, mrow = mag[K_HOLLOW]["scen"], mag[K_HOLLOW]["scenarios"]


# ====================================================================== requirements
NOTE = {"hollow": "hollow front: air between cover and foil outside the 44 mm former, as the 2.5 mm shell of the mass budget implies",
        "solid": "solid front: plastic between cover and foil over the whole face, as the panel's thermal models assumed (not in the mass budget)",
        "still air": "still air inside the housing (conduction only): the pessimistic bound",
        "radiating bay": "the air gaps inside the housing also radiate between plastic, laminate and painted surfaces of emissivity 0.9 (bare copper 0.05)"}


def note_of(name):
    front, bay = name.split(" front, ")
    return NOTE[front] + "; " + NOTE[bay]


for name in CASES:
    rec.require("REQ-SAF-001", f"face temperature in steady state at the limits of the basis ({P_RF:g} W RF, {P_HEAD_BUDGET:g} W in the head), {name}",
                S_[name]["face_at_rf_limit_C"], "C", T_LIMIT, "<=", note_of(name) + "; skin 2 mm, fat 5 mm, muscle; room 25 C; all RF loss in the wire")
for name in CASES:
    rec.require("REQ-RFC-011", f"average RF power that holds {T_LIMIT:g} C in steady state (sessions over {LONG_SESSION_S / 60:g} min), {name}", S_[name]["allowed_W_for_41C"], "W",
                P_RF_LONG, ">=", note_of(name))
for name in CASES:
    t41 = T1[name]["seconds_to_41C"]
    rec.require("REQ-RFC-011", f"time for which {P_RF:g} W can run in a seated head before the face reaches {T_LIMIT:g} C, {name}",
                T_END if t41 is None else t41, "s", LONG_SESSION_S, ">=",
                f"the basis allows the full limit for sessions up to {LONG_SESSION_S / 60:g} min; value capped at the 2 h simulated")
for name in CASES:
    rec.require("REQ-RFC-015", f"face after 30 min at {P_RF:g} W with a former of {K_BASIS:g} W/m/K (the condition of T-V11), {name}",
                T1[name]["face_C_at_1_10_30_60_120_min"][2], "C", T_LIMIT, "<=")
k_lo, k_hi = min(FORMER_KS), max(FORMER_KS)
for front in FRONTS:
    rec.require("REQ-RFC-015", f"face in steady state at the RF limit for formers of {k_lo:g} / {K_BASIS:g} / {k_hi:g} W/m/K, {front} front, still air",
                [formers[f"{front} front, {former_name(fk)}"]["face_at_rf_limit_C"] for fk in (k_lo, K_BASIS, k_hi)], "C", note="information")
worst_fault = max(rows["cut after 1.0 s"]["face_peak_C"], gfault[f"Gy at {I_GRAD_LIMIT:g} A"]["face_after_60_s_C"], gfault[f"Gx at {I_GRAD_LIMIT:g} A"]["face_after_60_s_C"])
rec.require("REQ-SAF-001", "largest face temperature in the single faults the basis allows (transmitter stuck for the 1 s of T-V14; a gradient channel held at its "
            "current limit for 60 s)", worst_fault, "C", T_NEVER, "<=", "hollow front, from the hottest state normal use allows; the gradient limit of the basis bounds the current, "
            "not its duration; the bay hardly matters within a minute")
basis_trip = TRIP_SENSORS[0]
rec.require("REQ-SAF-002", f"face temperature when the trip acts at its upper tolerance in slow heating; sensor at the {basis_trip}, hollow front, still air",
            slow[K_HOLLOW][basis_trip]["face_when_it_reads_the_upper_trip_tolerance_C"], "C", T_NEVER, "<=", "'sensor on the former under the coil' read as the back of the former")
tr = trip_rows[f"{basis_trip}; trip at its upper tolerance"]
rec.require("REQ-SAF-002", f"face peak when a transmitter stuck at {P_PEAK:g} W is ended by the trip alone; sensor at the {basis_trip}",
            tr["face_peak_C"] if tr["face_peak_C"] is not None else 99.0, "C", T_NEVER, "<=", f"trip after {tr['trip_after_s']} s; 99 means the sensor never reaches the trip value in 120 s")
wire_trip = TRIP_SENSORS[3]
cool = rf_cases[K_HOLLOW]["cooler"]
rec.require("REQ-SAF-002", f"the same with the sensor in the {wire_trip}: trip delay (s) and face peak (C) from an idle head, from the {DEPTHS[1] * 1e3:g} mm protocol, "
            "and from the hottest normal state",
            [[c[f"{wire_trip}; trip at its upper tolerance"]["trip_after_s"], c[f"{wire_trip}; trip at its upper tolerance"]["face_peak_C"]] for c in cool.values()]
            + [[trip_rows[f"{wire_trip}; trip at its upper tolerance"]["trip_after_s"], trip_rows[f"{wire_trip}; trip at its upper tolerance"]["face_peak_C"]]], "s, C",
            note="information; in the hottest normal state this sensor may already read above the trip level, which is not a response time: see the next line")
rec.require("REQ-SAF-002", f"reading of the sensor in the {wire_trip} when the face is at {T_LIMIT:g} C in normal use, hollow and solid front, still air",
            [slow[k][wire_trip]["reads_when_the_face_is_at_its_limit_C"] for k in (K_HOLLOW, K_SOLID)], "C",
            note=f"information: above the {T_TRIP + TRIP_TOL:g} C at which the trip must have acted, so an unchanged trip would cut normal use; RF power at which a trip at its "
            f"lower tolerance acts with this sensor: {slow[K_HOLLOW][wire_trip]['rf_power_at_which_a_trip_at_its_lower_tolerance_acts_W']:.2f} W (hollow), "
            f"{slow[K_SOLID][wire_trip]['rf_power_at_which_a_trip_at_its_lower_tolerance_acts_W']:.2f} W (solid)")
rec.require("REQ-SAF-002", "sensor reading minus hottest face point at the RF limit, five positions, hollow front, still air",
            [S_[K_HOLLOW]["trip_sensor_minus_face_K"][n] for n in TRIP_SENSORS], "K", note="information; order: " + "; ".join(TRIP_SENSORS))
for name in CASES:
    rec.require("REQ-SYS-003", f"face temperature with {P_HEAD_MAX:g} W dissipated in the head ({P_RF:g} W RF, the rest in the bay), {name}", p25[name], "C", T_LIMIT, "<=")
rec.require("REQ-SYS-003", f"head dissipation that holds {T_LIMIT:g} C when it is shared as in the budget of the basis; order: " + "; ".join(CASES),
            [total_allowed[name] for name in CASES], "W", note="information")
basis_mag = MAG_SENSORS[0]
allowed_key = "largest_depth_error_mm_over_the_resolutions_the_requirement_allows"
for key in MAG_FRONTS:
    tabk = mag[key]["sensor_positions"]
    worst_pos = max(MAG_SENSORS, key=lambda n: tabk[n][allowed_key])
    rec.require("REQ-PLT-009", f"largest slice-depth error with the sensor at the {basis_mag}, a resolution of {SENSOR_RES:g} K or better and a table renewed every "
                f"{TABLE_MIN:g} min or {TABLE_K:g} K; {key}", tabk[basis_mag][allowed_key] * MM, "m", SLICE_HOLD, "<=",
                f"worst of three scenarios, four stations and resolutions {RESOLUTIONS}; {max(tabk[basis_mag]['largest_depth_error_mm_with_the_table_of_the_basis'].values()):.3f} mm "
                f"at exactly {SENSOR_RES:g} K")
    rec.require("REQ-PLT-009", f"the same with the sensor at the worst of the five positions looked at ({worst_pos}); {key}", tabk[worst_pos][allowed_key] * MM, "m", SLICE_HOLD, "<=",
                "the basis does not say where the magnet sensor sits; positions: " + "; ".join(f"{n} {tabk[n][allowed_key]:.3f} mm" for n in MAG_SENSORS))
rec.require("REQ-PLT-009", "largest warming rate of the magnet after the first minute, cold head on skin without RF and with RF at the limit; order: " + "; ".join(MAG_FRONTS),
            [[mag[k]["scenarios"]["cold head on skin, electronics on, no RF"]["largest_rate_after_the_first_minute_K_per_min"],
              mag[k]["scenarios"][f"cold head on skin, RF at {P_RF:g} W"]["largest_rate_after_the_first_minute_K_per_min"]] for k in MAG_FRONTS], "K/min",
            note="information; the basis quotes 0.24 K/min from body heat")


# ====================================================================== figures
say("figures")


def full_map(m, vals):
    """Quarter face values (under-mask order) mirrored to the whole face."""
    h = m.h
    a = np.full(h.under.shape, np.nan)
    a[h.under] = vals
    nx = int(h.under[:, 0].sum())
    ny = int(h.under[0, :].sum())
    a = a[:nx, :ny]
    x, y = h.g.c[0][:nx] * 1e3, h.g.c[1][:ny] * 1e3
    return np.concatenate([-x[::-1], x]), np.concatenate([-y[::-1], y]), np.block([[a[::-1, ::-1], a[::-1, :]], [a[:, ::-1], a]])


fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
for ax_, key in zip(axs, (K_HOLLOW, K_SOLID)):
    m = models[key]
    x, y, a = full_map(m, m.rf(P_RF)["face"])
    key = key + " in the bay"
    im = ax_.pcolormesh(x, y, a.T, shading="nearest", cmap="inferno", vmin=36.0, vmax=max(43.0, np.nanmax(a)))
    ax_.contour(x, y, a.T, levels=[T_LIMIT], colors="w", linewidths=1.0)
    ax_.set_aspect("equal")
    ax_.set_title(f"{key}: {np.nanmax(a):.1f} C at {P_RF:g} W", fontsize=9)
    ax_.set_xlabel("x along B0 (mm)")
    ax_.set_ylabel("y (mm)")
fig.colorbar(im, ax=axs, label="patient-contact face (C); white line 41 C")
fig.savefig(HERE / "fig_face_map.png", dpi=110)
plt.close(fig)
rec.figure("fig_face_map.png")

fig, ax_ = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
for key, v in T1.items():
    t_, f_ = np.array(v["curve"][0]), np.array(v["curve"][1])
    ax_.plot(t_[1:] / 60.0, f_[1:], label=key, ls="-" if "hollow" in key else "--", lw=0.9 if "W/m/K" in key else 1.6)
ax_.axhline(T_LIMIT, color="k", lw=0.8)
ax_.axhline(T_NEVER, color="r", lw=0.8)
ax_.set_xscale("log")
ax_.set_xlim(0.2, T_END / 60.0)
ax_.set_xlabel(f"minutes after {P_RF:g} W of RF is switched on in a seated head")
ax_.set_ylabel("hottest point of the face (C)")
ax_.legend(fontsize=7)
ax_.set_title("Face temperature against time (black 41 C, red 43 C)", fontsize=10)
fig.savefig(HERE / "fig_face_vs_time.png", dpi=110)
plt.close(fig)
rec.figure("fig_face_vs_time.png")

fig, ax_ = plt.subplots(figsize=(10.0, 8.6), constrained_layout=True)
names = list(sens)
vals = [sens[n]["allowed_W_for_41C"] for n in names]
vals2 = [sens[n]["allowed_W_for_41C_loss_shared"] for n in names]
yy = np.arange(len(names))
ax_.barh(yy - 0.2, vals, 0.4, label="all RF loss in the wire (the basis)", color="tab:blue")
ax_.barh(yy + 0.2, vals2, 0.4, label="loss shared between wire, foil and tank card (second verification)", color="tab:orange")
ax_.axvline(P_RF, color="k", lw=0.8)
ax_.axvline(P_RF_LONG, color="k", lw=0.8, ls=":")
ax_.set_yticks(yy, names, fontsize=6)
ax_.invert_yaxis()
ax_.set_xlabel("average RF power that holds 41 C in steady state (W)\nlines: the two limits of the basis", fontsize=9)
ax_.legend(fontsize=7)
fig.savefig(HERE / "fig_allowed_power.png", dpi=110)
plt.close(fig)
rec.figure("fig_allowed_power.png")

fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
for t_off in (0.3, 1.0):
    o = rf_fault(start, p_start0, ts, s_coil, t_off)
    axs[0].plot(te, o["face"].max(axis=1), label=f"face, cut after {t_off} s")
o = rf_fault(start, p_start0, ts, s_coil, 1.0)
axs[0].plot(te, o["trip"][:, 0], ls=":", label="sensor at the back of the former (1 s case)")
axs[0].plot(te, o["trip"][:, 3], ls="--", label="sensor in the wire plane (1 s case)")
axs[0].axhline(T_NEVER, color="r", lw=0.8)
axs[0].set_xlim(0, 40)
axs[0].set_xlabel(f"s after the transmitter sticks at {P_PEAK:g} W")
axs[0].set_ylabel("C")
axs[0].legend(fontsize=7)
for name, ser in (("Gx", s_gx), ("Gy", s_gy)):
    p_g = I_GRAD_LIMIT**2 * r_grad[name]
    o = at(ts, ser, te)
    axs[1].plot(te, (start["face"][None, :] + p_g * o["face"]).max(axis=1), label=f"face, {name} held at {I_GRAD_LIMIT:g} A ({p_g:.0f} W)")
    axs[1].plot(te, (start["board"][None, :] + p_g * o["board"]).max(axis=1), ls=":", label=f"hottest point of the board, {name}")
axs[1].axhline(T_NEVER, color="r", lw=0.8)
axs[1].set_ylim(35, 130)
axs[1].set_xlim(0, 120)
axs[1].set_xlabel("s after a gradient channel sticks")
axs[1].legend(fontsize=7)
fig.suptitle("Single faults from the hottest state normal use allows, hollow front, still air (red: 43 C)", fontsize=10)
fig.savefig(HERE / "fig_faults.png", dpi=110)
plt.close(fig)
rec.figure("fig_faults.png")

fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9), constrained_layout=True)
o = scen[f"cold head on skin, RF at {P_RF:g} W"]
axs[0].plot(tl / 60, o["magnet"][:, 0], "k", label="mean of the plate")
axs[0].plot(tl / 60, o["teff"][:, 1], "tab:red", label="field-weighted, 10 mm station")
for i, name in enumerate(MAG_SENSORS):
    axs[0].plot(tl / 60, o["msens"][:, i], lw=0.8, ls="--", label=name)
axs[0].set_xlabel("minutes after a cold head is put on skin with RF at the limit")
axs[0].set_ylabel("C")
axs[0].legend(fontsize=6)
axs[0].set_title("hollow front, still air", fontsize=9)
cub = np.array(mrow[f"cold head on skin, RF at {P_RF:g} W"]["cube_temperatures_at_30_min_C"])
fullc = np.block([[cub[::-1, ::-1], cub[::-1, :]], [cub[:, ::-1], cub]])
im = axs[1].imshow(fullc.T, origin="lower", cmap="viridis", extent=(-51, 51, -51, 51))
axs[1].set_title("cube temperatures after 30 min (C)", fontsize=9)
axs[1].set_xlabel("x along B0 (mm)")
fig.colorbar(im, ax=axs[1])
for j, d in enumerate(DEPTHS):
    axs[2].plot(tl / 60, dz_per_K[j] * (o["teff"][:, j] - o["teff"][0, j]) * 1e3, label=f"{d * 1e3:g} mm station")
axs[2].axhline(-SLICE_HOLD * 1e3, color="k", lw=0.8)
axs[2].set_xlabel("minutes")
axs[2].set_ylabel("slice depth drift at fixed frequency (mm)")
axs[2].legend(fontsize=7)
fig.savefig(HERE / "fig_magnet_drift.png", dpi=110)
plt.close(fig)
rec.figure("fig_magnet_drift.png")

# section y = 0 of the primary model at the limits of the basis
tfull = g0.full(u_full)
fig, ax_ = plt.subplots(figsize=(8.5, 3.8), constrained_layout=True)
sel = g0.c[2] < 0.03
im = ax_.pcolormesh(g0.xl * 1e3, g0.zl[: sel.sum() + 1] * 1e3, tfull[:, 0, sel].T, cmap="inferno", vmin=25.0, vmax=np.nanmax(tfull))
ax_.set_xlim(0, 90)
ax_.invert_yaxis()
ax_.set_xlabel("x along B0 (mm), from the coil axis")
ax_.set_ylabel("z (mm): head above 0, tissue below")
ax_.set_title(f"Section through the head on tissue at {P_RF:g} W RF, {P_HEAD_BUDGET:g} W in the head, hollow front, still air", fontsize=9)
fig.colorbar(im, ax=ax_, label="C")
fig.savefig(HERE / "fig_section.png", dpi=110)
plt.close(fig)
rec.figure("fig_section.png")

rec.output("linear_solver", {"worst_relative_residual": max([worst_res[0]] + [m.h.g.worst_residual for m in models.values() if m.h is not None]),
                             "method": "conjugate gradients with an incomplete Cholesky factor; 1e-10 for steady states, 1e-8 for time steps"})
rec.note("Model, not measurement. The tissue values are written from memory and UNVERIFIED; the face temperature moves by more with the housing front and "
         "the tissue stack than with the former above 2 W/m/K. T-V11 on a phantom with a fat-like layer, run to steady state, replaces all of this.")
rec.write()
for v in rec.data["validation"]:
    print(f"  {'ok  ' if v['passed'] else 'FAIL'} {v['name']}: {v['value']:.6g} against {v['expected']:.6g} (error {v['error']:.2e}, tolerance {v['tolerance']:g})")
for r in rec.data["requirements"]:
    print(f"  {'info' if r['passed'] is None else ('met ' if r['passed'] else 'NOT ')} {r['id']} {r['quantity']}: {r['value']} {r['unit']} (limit {r['comparison']} {r['limit']})")
say("done")
