"""S05 - eddy currents and ringing of the head after gradient and RF pulses.

A  Gradient pulses (8 A, 30 us edges, 300 us plateau): three-dimensional transient eddy currents in
   the 35 um foil and in the 64 magnet cubes, insulated from each other or shorted into one plate
   (eddylib: partial-element integral method, exact in time by eigenmodes).  Residual gradient,
   rise time and efficiency in tissue.
B  RF pulses: what the foil keeps after a pulse (axisymmetric modes).
C  Mechanics: bending modes of the gradient board with the foil (Kirchhoff plate finite elements),
   Lorentz forces of the gradient currents in the field of the plate magnet, and the change of the
   coil inductance that the motion causes.
D  Ultrasonic ringing at the Larmor frequency: Lorentz traction of the RF image currents on foil,
   winding and magnet plating in the static field, plane waves through the layers of the stack, and
   the voltage the motion induces back in the coil, against the thermal noise of one echo.

Run:   python studies/validation/S05_eddy_ringing/run.py [--quick] [--threads N]
       (full run: 8 to 15 minutes on 4 threads of a shared machine and 5 GB, sent to the queue or to the Colab
        machine; --quick: 25 to 55 s on two threads with coarse grids)
Writes results.json and the figures next to this file.  Nothing here has been built or measured.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

QUICK = "--quick" in sys.argv
THREADS = sys.argv[sys.argv.index("--threads") + 1] if "--threads" in sys.argv else ("2" if QUICK else "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", THREADS)
os.environ.setdefault("OMP_NUM_THREADS", THREADS)

import magpylib as magpy  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402,F401
from scipy import linalg  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "S03_rf_coil_fields"))
import eddylib as ed  # noqa: E402
import gradboard as gb  # noqa: E402
import mechlib as me  # noqa: E402
import nonaxi as na  # noqa: E402
import rflib as rf  # noqa: E402
from vp import ROOT, Record, basis  # noqa: E402

mm, um, us = 1e-3, 1e-6, 1e-6
MU0 = ed.MU0
KB = 1.380649e-23
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f} s] {msg}", flush=True)


b = basis()
rec = Record("S05", "Eddy currents and ringing from gradient and RF pulses in foil, board and magnet cubes", __file__, quick=QUICK)

# ------------------------------------------------------------------ design basis
DEPTHS = [float(x) for x in b["plate_depth_m"]]
FREQS = [float(x) for x in b["plate_larmor_Hz"]]
T_FOIL = b["rf_shield_copper_thickness_min_m"]
Z_COIL = -b["coil_wire_centre_to_skin_m"]
Z_FOIL_TOP = Z_COIL - b["rf_shield_behind_coil_m"]
Z_MAG = -b["plate_face_to_skin_m"]
Z_BOARD = -b["grad_board_behind_skin_m"]
CUBE, PITCH = b["plate_cube_edge_m"], b["plate_pitch_m"]
N_ALONG, N_ACROSS = int(b["plate_cubes_along_b0_count"]), int(b["plate_cubes_across_count"])
I_GRAD, T_RISE, T_FLAT = b["grad_current_operating_max_A"], b["grad_rise_time_max_s"], b["grad_pulse_length_s"]
GX_MIN = [float(x) for x in b["grad_x_efficiency_min_T_per_m_per_A"]]
GY_MIN = [float(x) for x in b["grad_y_efficiency_min_T_per_m_per_A"]]
RADII = np.linspace(b["coil_radius_inner_m"], b["coil_radius_outer_m"], int(b["coil_turns_count"]))

# inputs that the design basis does not hold
SIG_CU = 1.0 / rf.RHO_CU
RHO_NDFEB = 1.4e-6
BOARD = dict(thickness=abs(Z_MAG - Z_FOIL_TOP), young=22e9, poisson=0.15, density=1850.0, loss_factor=0.02)
ACOUSTIC = {  # name: (density kg/m3, longitudinal speed m/s, shear speed m/s, quality factor)
    "cover (polycarbonate)": (1200.0, 2250.0, 950.0, 40.0),
    "former (filled epoxy)": (1900.0, 2900.0, 1450.0, 30.0),
    "foil (copper)": (8960.0, 4760.0, 2325.0, 2000.0),
    "board (glass epoxy)": (1850.0, 3000.0, 1600.0, 30.0),
    "bond (epoxy)": (1150.0, 2500.0, 1150.0, 20.0),
    "soft layer (silicone)": (1100.0, 1000.0, 100.0, 5.0),
    "magnet (NdFeB)": (7500.0, 5000.0, 2930.0, 1000.0),
    "tray (plastic)": (1300.0, 2400.0, 1000.0, 30.0),
    "lossy backing (loaded epoxy)": (3000.0, 2000.0, 1000.0, 5.0)}
Q_NDFEB_RANGE = (300.0, 1000.0, 3000.0)
rec.input("gradient_pulse", dict(current_A=I_GRAD, rise_s=T_RISE, plateau_s=T_FLAT), "design_basis.yaml grad_current_operating_max_A, grad_rise_time_max_s, grad_pulse_length_s")
rec.input("gradient_board_pattern", dict(turns=gb.N_TURNS, trace_pitch_m=gb.PITCH, gx_working_legs_m=gb.X_WORK, return_legs_m=gb.X_RET, half_length_m=gb.Y_HALF, z_m=Z_BOARD),
          "REQ-GRD-001/-002 (8 turns per section, legs at +-10 mm) and the winding of the imaging memo (studies/design_basis/imaging/s04_gradients); z from grad_board_behind_skin_m")
rec.input("stack", dict(z_foil_top_m=Z_FOIL_TOP, foil_thickness_m=T_FOIL, z_magnet_face_m=Z_MAG, cube_m=CUBE, pitch_m=PITCH), "design_basis.yaml rf_shield_*, plate_*")
rec.input("foil_size_m", [N_ALONG * PITCH, N_ACROSS * PITCH], "modelling decision: the foil covers the plate (the basis gives no size); "
          "a foil of six cube pitches (76.5 mm square) is run alone as a design option")
rec.input("copper_conductivity_S_per_m", SIG_CU, "annealed copper at 20 C, as in S03")
rec.input("ndfeb_resistivity_ohm_m", RHO_NDFEB, "literature via the imaging memo (N52 data sheet 130 to 150 uohm cm); supplier data sheets give 1.1 to 1.7 uohm m")
rec.input("board", BOARD, "engineering estimate: glass-epoxy laminate that fills the 1.3 mm between foil and magnet face; modulus 22 GPa, loss factor 0.02 (UNVERIFIED)")
rec.input("acoustic_properties_density_cl_cs_q", ACOUSTIC,
          "engineering estimates, UNVERIFIED (no source opened): handbook-class values; NdFeB speeds from E = 160 GPa, Poisson 0.24, 7500 kg/m3 "
          "(supplier data sheets give 140 to 200 GPa); the quality factor of sintered NdFeB at 2 to 3 MHz is not known and is varied from 300 to 3000")


# ------------------------------------------------------------------ static field of the plate (magpylib)
def plate_magnet():
    cubes = []
    for i in range(N_ALONG):
        for j in range(N_ACROSS):
            cubes.append(magpy.magnet.Cuboid(polarization=(b["plate_remanence_T"], 0, 0), dimension=(CUBE, CUBE, CUBE),
                                             position=((i - (N_ALONG - 1) / 2) * PITCH, (j - (N_ACROSS - 1) / 2) * PITCH, Z_MAG - CUBE / 2)))
    return magpy.Collection(*cubes)


PLATE = plate_magnet()
b0_axis = PLATE.getB(np.array([[0, 0, d] for d in DEPTHS]))[:, 0]
s01 = sorted(p.relative_to(ROOT).as_posix() for p in HERE.parent.glob("S01_*/results.json"))
rec.input("static_field_source", "magpylib model of the 64 cubes" + ("; an S01 results file exists (" + s01[0] + ") but its field map is not read" if s01
                                                                     else "; no S01 results in this worktree"),
          "design_basis.yaml plate_remanence_T, plate_cube_edge_m, plate_pitch_m, plate_face_to_skin_m, plate_cubes_*_count")
worst = int(np.argmax(np.abs(b0_axis / np.array(b["plate_b0_on_axis_T"]) - 1)))
rec.validate("static field of the plate on the axis (magpylib) against the design basis", float(abs(b0_axis[worst])), b["plate_b0_on_axis_T"][worst], 2e-3,
             "plate_b0_on_axis_T of the chief's baseline study (worst of four depths)")

# ================================================================== A. gradient eddy currents
log("eddy-current solver checks")
rec.validate("double volume integral of 1/r over the unit cube (inductance kernel)", float(ed.box_pair_integral(np.zeros((1, 3)), (1, 1, 1), (1, 1, 1), (10, 10, 10))[0]),
             1.8823126443896, 1e-5, "known constant 1.88231264...")

# Maxwell's receding image: step current in a loop over a large thin sheet, field on the far side
n_chk, l_chk = (40, 0.32) if QUICK else (64, 0.32)
sheet = ed.EddySystem([ed.Body("sheet", (-l_chk / 2, -l_chk / 2, -T_FOIL / 2), (l_chk / n_chk, l_chk / n_chk, T_FOIL), (n_chk, n_chk, 1), SIG_CU)]).assemble().modes()
ph = np.linspace(0, 2 * np.pi, 241)
r_loop, h_loop = 30 * mm, 15 * mm
la = np.column_stack([r_loop * np.cos(ph), r_loop * np.sin(ph), np.full(241, h_loop)])
m_loop = sheet.source_vector(lambda p: gb.a_segments(p, la[:-1], la[1:]))
bz_map = (sheet.C.T @ sheet.field_matrix(np.array([[0.0, 0.0, -15 * mm]]))[2].T).T
v_rec = 2.0 / (MU0 * SIG_CU * T_FOIL)


def b_loop(z):
    return MU0 * r_loop**2 / 2 / (r_loop**2 + z**2) ** 1.5


t_chk = np.array([5.0, 10.0, 20.0, 40.0]) * us
eddy_chk = sheet.response(m_loop, t_chk, np.array([0.0, 1e-9]), np.array([0.0, 1.0]), bz_map)[:, 0]
tot_chk, ref_chk = b_loop(30 * mm) + eddy_chk, b_loop(30 * mm) - b_loop(30 * mm + v_rec * t_chk)
worst = int(np.argmax(np.abs(tot_chk / ref_chk - 1)))
rec.validate("field behind a thin sheet after a current step (transient eddy solver)", float(tot_chk[worst]), float(ref_chk[worst]), 2e-2,
             "Maxwell's receding image: the eddy currents act behind the sheet as a negative copy of the source that recedes at 2 / (mu0 sigma t) = "
             f"{v_rec:.0f} m/s; loop 30 mm at 15 mm, 5 to 40 us after the step (worst of four times)")
# time for the far-side field to reach half its final value: the diffusion-time form of the same closed form
tt_half = np.linspace(1, 60, 2361) * us
tot_half = b_loop(30 * mm) + sheet.response(m_loop, tt_half, np.array([0.0, 1e-9]), np.array([0.0, 1.0]), bz_map)[:, 0]
t_half = float(np.interp(0.5 * b_loop(30 * mm), tot_half, tt_half))
z_half = math.sqrt((r_loop**2 + (30 * mm) ** 2) * 2 ** (2 / 3) - r_loop**2)          # where the on-axis field of the loop is half its value at 30 mm
rec.validate("time for the field behind the sheet to reach half its final value", t_half, (z_half - 30 * mm) / v_rec, 2e-2,
             "diffusion time from the receding image: the image has to recede until its field is half the source field")
del sheet

# conducting cube in a uniform field ramp: loss in the resistance-limited limit (torsion function of the square)
sig_nd = 1.0 / RHO_NDFEB


def cube_loss(n):
    s = ed.EddySystem([ed.Body("cube", (-CUBE / 2,) * 3, (CUBE / n,) * 3, (n, n, n), sig_nd)])
    mv = s.source_vector(lambda p: np.column_stack([-p[:, 1] / 2, p[:, 0] / 2, 0 * p[:, 0]]))
    r_loop_m = (s.C.T @ (s.res[:, None] * s.C.toarray()))
    return float(mv @ np.linalg.solve(r_loop_m, mv)), s


p4, _ = cube_loss(4)
p6, s6 = cube_loss(6)
p_ref = 0.1405770 / 4 * sig_nd * CUBE**5
rec.validate("eddy loss of a conducting cube in a uniform field ramp (volume cells, extrapolated from 4 and 6 cells per edge)", (36 * p6 - 16 * p4) / 20, p_ref, 2e-2,
             "P = sigma (dB/dt)^2 a^5 J / 4 with the torsion constant of the square J = 0.140577; the single grids are low by "
             f"{(1 - p4 / p_ref) * 100:.0f} % (4 cells) and {(1 - p6 / p_ref) * 100:.0f} % (6 cells): second-order convergence, so results are extrapolated")
loss_ratio = {n: cube_loss(n)[0] / p_ref for n in (2, 3)} | {4: p4 / p_ref, 6: p6 / p_ref}
loss_pairs = {"2+3": (9 * loss_ratio[3] - 4 * loss_ratio[2]) / 5, "3+4": (16 * loss_ratio[4] - 9 * loss_ratio[3]) / 7, "4+6": (36 * loss_ratio[6] - 16 * loss_ratio[4]) / 20}
rec.output("cube_loss_over_closed_form", dict(single_grid_cells_per_edge=loss_ratio, extrapolated_from_two_grids=loss_pairs,
           note="the design case runs on 3 and 4 cells per cube edge; the shorted plate is one body on 2 and 3 cells per cube edge and has its own check"))
if not QUICK:
    rec.validate("eddy loss of one cube on the grids of the design case (3 and 4 cells per edge, extrapolated)", loss_pairs["3+4"] * p_ref, p_ref, 5e-2,
                 "the same closed form; tolerance set by the use: the insulated cubes add 4 to 6 points to the lag of the gradient at the end of the ramp "
                 "and nothing 100 us after a pulse, so 5 % of their loss is 0.3 points")


def bar_filaments(s, fvec, k=8):
    """The bars that carry current in the face-current vector fvec, each as a bundle of k x k straight filaments
    (k across the width of a foil bar): start points, end points and currents."""
    a, e, c = [], [], []
    for i in np.flatnonzero(np.abs(fvec) > 1e-12):
        d = int(s.dirn[i])
        o = [x for x in range(3) if x != d]
        ku, kv = (k if s.size[i, o[0]] > 1e-4 else 1), (k if s.size[i, o[1]] > 1e-4 else 1)
        for u in (np.arange(ku) + 0.5) / ku - 0.5:
            for v in (np.arange(kv) + 0.5) / kv - 0.5:
                p = s.centre[i].copy()
                p[o[0]] += u * s.size[i, o[0]]
                p[o[1]] += v * s.size[i, o[1]]
                half = np.zeros(3)
                half[d] = 0.5 * s.length[i]
                a.append(p - half), e.append(p + half), c.append(fvec[i] / (ku * kv))
    return np.array(a), np.array(e), np.array(c)


def neumann_bundles(b1, b2, order=6):
    """Mutual inductance of two sets of straight filaments with currents: exact vector potential of every segment
    of the first set, Gauss rule along the segments of the second."""
    (a1, e1, c1), (a2, e2, c2) = b1, b2
    total = 0.0
    for x, wgt in zip(*np.polynomial.legendre.leggauss(order)):
        pts = a2 + (0.5 * x + 0.5) * (e2 - a2)
        acc = sum(c * gb.a_segments(pts, a1[c1 == c], e1[c1 == c]) for c in np.unique(c1))
        total += 0.5 * wgt * float(np.sum(c2 * np.einsum("pd,pd->p", acc, e2 - a2)))
    return total


def foil_block_check(n=3):
    """A loop in the foil over a loop in the top layer of a cube, on the grids of the study (foil cells half the
    cube cells): the entry of the inductance matrix against the Neumann integral of the same bars."""
    hf, hm = PITCH / (2 * n), PITCH / n
    foil = ed.Body("foil", (-PITCH, -PITCH, Z_FOIL_TOP - T_FOIL), (hf, hf, T_FOIL), (4 * n, 4 * n, 1), SIG_CU)
    ii, jj, _ = np.indices((2 * n, 2 * n, n))
    s = ed.EddySystem([foil, ed.Body("magnet", (-PITCH, -PITCH, Z_MAG - PITCH), (hm,) * 3, (2 * n, 2 * n, n), sig_nd, (ii // n) * 2 + (jj // n))]).assemble()
    lf, lm = s.loop_slices
    nodes = -PITCH + hf * (1 + np.arange(4 * n - 1))
    nx_, ny_ = np.meshgrid(nodes, nodes, indexing="ij")
    c_f = (np.maximum(np.abs(nx_ - 0.5 * PITCH), np.abs(ny_ - 0.5 * PITCH)) < 0.3 * PITCH).ravel().astype(float)      # stream function 1 on a patch over one cube
    f_f = s.C[:, lf] @ c_f

    def psi(x, y):                                          # stream function 1 on the inner cell corners of that cube
        return ((x > 1e-9) & (x < PITCH - 1e-9) & (y > 1e-9) & (y < PITCH - 1e-9)).astype(float)
    f_m = np.zeros(s.n_face)
    sx, sy, _ = s.face_slices[1]
    cx, cy = s.centre[sx], s.centre[sy]
    top = Z_MAG - hm / 2
    f_m[sx] = np.where(np.abs(cx[:, 2] - top) < 1e-9, psi(cx[:, 0], cx[:, 1] + hm / 2) - psi(cx[:, 0], cx[:, 1] - hm / 2), 0.0)
    f_m[sy] = np.where(np.abs(cy[:, 2] - top) < 1e-9, psi(cy[:, 0] - hm / 2, cy[:, 1]) - psi(cy[:, 0] + hm / 2, cy[:, 1]), 0.0)
    c_m = s.C[:, lm].T @ f_m                                # the loop basis of a block is orthonormal
    if np.abs(s.C[:, lm] @ c_m - f_m).max() > 1e-9:
        raise RuntimeError("the test loop in the cube is not divergence-free")
    l_fm, l_ff, l_mm = float(c_f @ s.M[lf, lm] @ c_m), float(c_f @ s.M[lf, lf] @ c_f), float(c_m @ s.M[lm, lm] @ c_m)
    return l_fm, neumann_bundles(bar_filaments(s, f_f), bar_filaments(s, f_m)), l_fm / math.sqrt(l_ff * l_mm)


l_fm, l_ref, k_fm = foil_block_check()
rec.validate("mutual inductance of a loop in the foil and a loop in a magnet cube (foil-to-magnet block of the inductance matrix)", l_fm, l_ref, 5e-3,
             f"Neumann integral with every bar as a bundle of 8 x 8 filaments (independent of the tabulated box integrals); coupling coefficient of the two loops {k_fm:.2f}")
tau_cube = {}
for n in (3, 4, 6):
    s = cube_loss(n)[1].assemble().modes()
    tau_cube[n] = float(1.0 / s.lam[0])
tau_cube["extrapolated_4_6"] = (36 * tau_cube[6] - 16 * tau_cube[4]) / 20
tau_cube["extrapolated_3_4"] = (16 * tau_cube[4] - 9 * tau_cube[3]) / 7
rec.output("cube_slowest_time_constant_s", tau_cube)

gx_a, gx_b = gb.segments(gb.gx_paths(Z_BOARD))
gy_a, gy_b = gb.segments(gb.gy_paths(Z_BOARD))
two_a = np.array([[10 * mm, -5.0, 0.0], [-10 * mm, 5.0, 0.0]])
two_b = np.array([[10 * mm, 5.0, 0.0], [-10 * mm, -5.0, 0.0]])
h_w = 16.4 * mm
g_num = (gb.b_segments(np.array([[0.1 * mm, 0, h_w]]), two_a, two_b)[0, 0] - gb.b_segments(np.array([[-0.1 * mm, 0, h_w]]), two_a, two_b)[0, 0]) / (0.2 * mm)
rec.validate("gradient of an anti-parallel wire pair (segment Biot-Savart)", abs(float(g_num)), 2 * MU0 / math.pi * 10 * mm * h_w / ((10 * mm) ** 2 + h_w**2) ** 2, 1e-3,
             "closed form 2 mu0 L h / (pi (L^2 + h^2)^2) for two infinite wires at +-10 mm")

DX = 0.25 * mm
OBS = np.array([[s * DX, 0, d] for d in DEPTHS for s in (1, -1)] + [[0, s * DX, d] for d in DEPTHS for s in (1, -1)])
g_static = {"Gx": [gb.gradient_on_axis(gb.gx_paths(Z_BOARD), d, 0) for d in DEPTHS], "Gy": [gb.gradient_on_axis(gb.gy_paths(Z_BOARD), d, 1) for d in DEPTHS]}
panel = ROOT / "studies" / "design_basis" / "imaging" / "s04_gradients" / "results.json"
if panel.exists():
    pc = json.loads(panel.read_text(encoding="utf-8"))["A_coils"]
    mine = np.abs(np.array(g_static["Gx"] + g_static["Gy"])) * 1e3
    theirs = np.abs(np.array([pc[key]["efficiency_mT_per_m_per_A"][f"{d * 1e3:.0f}"] for key in ("Gx_two_wire_L10", "Gy_quadrupole") for d in DEPTHS]))
    worst = int(np.argmax(np.abs(mine / theirs - 1)))
    rec.validate("static efficiency of the Gx and Gy windings at four depths against the imaging panel's model", float(mine[worst]), float(theirs[worst]), 1e-3,
                 "studies/design_basis/imaging/s04_gradients/results.json (magpylib current lines, the panel's own winding code); mT/m/A, worst of eight")
T_KNOTS = np.array([0.0, T_RISE, T_RISE + T_FLAT, 2 * T_RISE + T_FLAT])
I_KNOTS = np.array([0.0, 1.0, 1.0, 0.0])
T_END = float(T_KNOTS[-1])
TT = np.arange(0.0, T_END + 620 * us, 1.0 * us)
CUR = np.interp(TT, T_KNOTS, I_KNOTS)


FOIL_SMALL = (6, 6)          # cube pitches: 76.5 mm square, the smallest foil that covers the gradient windings (|x| <= 36 mm, |y| <= 30 mm)


def foil_body(n, thickness=T_FOIL, pitches=(N_ALONG, N_ACROSS)):
    """Foil of pitches[0] x pitches[1] cube pitches, centred; n cells along the full plate, so a smaller foil keeps the cell size."""
    px, py = pitches
    nx, ny = n * px // N_ALONG, n * py // N_ACROSS
    return ed.Body("foil", (-px * PITCH / 2, -py * PITCH / 2, Z_FOIL_TOP - thickness), (px * PITCH / nx, py * PITCH / ny, thickness), (nx, ny, 1), SIG_CU)


def magnet_body(n, insulated=True):
    shape = (N_ALONG * n, N_ACROSS * n, n)
    ii, jj, _ = np.indices(shape)
    block = (ii // n) * N_ACROSS + (jj // n) if insulated else np.zeros(shape, int)
    return ed.Body("magnet", (-N_ALONG * PITCH / 2, -N_ACROSS * PITCH / 2, Z_MAG - PITCH), (PITCH / n,) * 3, shape, sig_nd, block)


N_EIG = 4500                 # above this number of loop currents the response is stepped in time instead of decomposed into modes
STAGES = [(0.02 * us, 50), (0.1 * us, 40), (0.5 * us, 110), (1.0 * us, 920)]      # time steps of the stepped solution: 0 to 980 us


def gradient_transient(bodies, label, keep_blocks=False, matrices=None, method=None):
    """Gradient on the axis against time, per ampere, for both coils: (2, len(DEPTHS), len(TT)); some facts about
    the run; and the loop matrices of each body (if asked for)."""
    t1 = time.time()
    s = ed.EddySystem(bodies, log=log)
    if matrices is None:
        s.assemble()
    else:
        s.M, s.R = matrices
    blocks = [(s.M[ls, ls].copy(), s.R[ls, ls].copy()) for ls in s.loop_slices] if keep_blocks else None
    fmat = (s.C.T @ s.field_matrix(OBS)[0].T).T                          # Bx at the observation points per loop current
    nd = len(DEPTHS)
    dmap = np.vstack([(fmat[2 * k] - fmat[2 * k + 1]) / (2 * DX) for k in range(2 * nd)])       # d/dx rows, then d/dy rows
    mvs = [s.source_vector(lambda p, sa=sa, sb=sb: gb.a_segments(p, sa, sb)) for sa, sb in ((gx_a, gx_b), (gy_a, gy_b))]
    out = np.zeros((2, nd, len(TT)))
    method = method or ("modes" if s.n_loop <= N_EIG else "steps")
    info = dict(loop_currents=s.n_loop, method="exact by eigenmodes" if method == "modes" else "backward differences of second order, steps of 0.02 to 1 us")
    if method == "modes":
        s.modes()
        for c, name in enumerate(("Gx", "Gy")):
            eddy = s.response(mvs[c], TT, T_KNOTS, I_KNOTS, dmap[c * nd:(c + 1) * nd])
            out[c] = np.array(g_static[name])[:, None] * CUR[None, :] + eddy.T
            wgt = np.abs((s.V.T @ mvs[c]) * (dmap[c * nd + 1] @ s.V))     # weight of each mode in the gradient at 10 mm
            top = np.argsort(wgt)[::-1][:5]
            info[name] = dict(strongest_modes_time_constants_s=(1.0 / s.lam[top]))
        info["slowest_time_constant_s"] = float(1.0 / s.lam[0])
    else:
        t_u, res = s.unit_ramp_response(np.column_stack(mvs), [dmap[:nd], dmap[nd:]], STAGES)
        slopes = np.diff(I_KNOTS) / np.diff(T_KNOTS)
        jumps = np.diff(np.concatenate([[0.0], slopes, [0.0]]))            # change of slope at each knot
        for c, name in enumerate(("Gx", "Gy")):
            eddy = sum(j * np.array([np.interp(TT - tk, t_u, res[c][:, k], left=0.0) for k in range(nd)]) for tk, j in zip(T_KNOTS, jumps))
            out[c] = np.array(g_static[name])[:, None] * CUR[None, :] + eddy
    log(f"  {label}: {s.n_loop} loop currents, {info['method']}, {time.time() - t1:.0f} s")
    return out, info, blocks


def metrics(g, name):
    """Numbers of one gradient history g (len(DEPTHS), len(TT)) per ampere."""
    gs = np.array(g_static[name])
    rel = g / gs[:, None]
    i_up, i_flat, i_end = int(round(T_RISE / us)), int(round((T_RISE + T_FLAT) / us)), int(round(T_END / us))
    rows = []
    for k, d in enumerate(DEPTHS):
        r = rel[k]
        t90 = float(np.interp(0.9, r[:i_flat], TT[:i_flat]))
        t10 = float(np.interp(0.1, r[:i_flat], TT[:i_flat]))
        t99 = float(TT[np.argmax(np.abs(r[:i_flat] - 1) < 0.01)])
        tail = np.abs(r[i_end:])

        def settle(level):
            above = np.flatnonzero(tail > level)
            return float(TT[min(i_end + above[-1] + 1, len(TT) - 1)] - T_END) if len(above) else 0.0
        rows.append(dict(depth_m=d, efficiency_static_T_per_m_per_A=abs(gs[k]), efficiency_at_plateau_end_T_per_m_per_A=abs(g[k, i_flat]),
                         time_after_pulse_to_below_1pct_s=settle(0.01), time_after_pulse_to_below_0p1pct_s=settle(0.001),
                         fraction_at_end_of_ramp=float(r[i_up]), fraction_at_plateau_end=float(r[i_flat]), rise_10_90_s=t90 - t10, time_to_90pct_s=t90, time_to_99pct_s=t99,
                         residual_100us_after=float(r[i_end + 100]), residual_500us_after=float(r[i_end + 500]),
                         moment_fraction=float(np.trapezoid(r, TT) / (T_RISE + T_FLAT))))
    return rows


def richardson(coarse, fine, n_c, n_f):
    q = (n_f / n_c) ** 2
    return (q * fine - coarse) / (q - 1)


GRID = dict(ins=[(2, 32)], short=[(2, 32)], foil70=(2, 32)) if QUICK else dict(ins=[(3, 48), (4, 64)], short=[(2, 32), (3, 48)], foil70=(3, 48))


def torsion_constant(a, bb, terms=200):
    """Torsion constant of a rectangle a x bb (a >= bb): a bb^3 (1/3 - (64 bb / pi^5 a) * sum over odd n of tanh(n pi a / 2 bb) / n^5)."""
    n = np.arange(1, 2 * terms, 2)
    return a * bb**3 * (1 / 3 - 64 * bb / (math.pi**5 * a) * float(np.sum(np.tanh(n * math.pi * a / (2 * bb)) / n**5)))


def plate_loss(n):
    """Loss per (dB/dt)^2 of the shorted magnet of the study (one body, n cells per cube edge) in a uniform field ramp
    normal to the plate and along B0, resistance-limited, over the closed forms sigma J L / 4."""
    s = ed.EddySystem([magnet_body(n, False)])
    r_loop = s.C.T @ (s.res[:, None] * s.C.toarray())
    side, thick = N_ALONG * PITCH, PITCH
    out = []
    for a_fun, ref in ((lambda p: np.column_stack([-p[:, 1] / 2, p[:, 0] / 2, 0 * p[:, 0]]), sig_nd * torsion_constant(side, side) * thick / 4),
                       (lambda p: np.column_stack([0 * p[:, 0], -p[:, 2] / 2, p[:, 1] / 2]), sig_nd * torsion_constant(side, thick) * side / 4)):
        mv = s.source_vector(a_fun)
        out.append(float(mv @ np.linalg.solve(r_loop, mv)) / ref)
    return np.array(out)


if N_ALONG == N_ACROSS:
    pl = {n: plate_loss(n) for n, _ in GRID["short"]}
    ns_pl = sorted(pl)
    pl_x = richardson(pl[ns_pl[0]], pl[ns_pl[1]], ns_pl[0], ns_pl[1]) if len(ns_pl) > 1 else pl[ns_pl[0]]
    rec.output("shorted_plate_loss_over_closed_form", dict(cells_per_cube_edge=ns_pl, extrapolated=len(ns_pl) > 1, field_normal_to_the_plate=float(pl_x[0]),
               field_along_b0=float(pl_x[1]), single_grids={n: v for n, v in pl.items()}))
    rec.validate("eddy loss of the shorted plate in a field ramp normal to it, on the grids the study uses" + (" (extrapolated)" if len(ns_pl) > 1 else ""),
                 float(pl_x[0]), 1.0, 2e-2, "P = sigma (dB/dt)^2 J t / 4, J the torsion constant of the 102 mm square; ratio to the closed form")
    if len(ns_pl) > 1:
        rec.validate("eddy loss of the shorted plate in a field ramp along B0, on the grids the study uses (extrapolated)", float(pl_x[1]), 1.0, 2e-2,
                     "P = sigma (dB/dt)^2 J L / 4, J the torsion constant of the 102 x 12.75 mm section; ratio to the closed form "
                     f"(single grids: {pl[ns_pl[0]][1]:.2f} and {pl[ns_pl[1]][1]:.2f})")
log("gradient transients")
cases, hist, mode_info = {}, {}, {}
runs = {}
for n_c, n_f in GRID["ins"]:
    bodies = [foil_body(n_f), magnet_body(n_c, True)]
    rec.validate(f"cell faces that can carry current in the insulated magnet, {n_c} cells per cube edge", float(sum(bodies[1].n_face)),
                 float(N_ALONG * N_ACROSS * 3 * n_c**2 * (n_c - 1)), 0.5, "64 separate cubes of 3 n^2 (n - 1) inner faces each: no face joins two cubes", relative=False)
    out, info, blocks = gradient_transient(bodies, f"foil {n_f} x {n_f} + insulated cubes, {n_c} cells per edge", keep_blocks=True)
    runs[("ins", n_c)] = (out, info)
    if ("check", 0) not in runs and info["method"].startswith("exact"):
        # the time stepper against the exact modal solution on the same system (before it is used on the larger ones)
        runs[("check", 0)] = out
        stepped = gradient_transient(bodies, "  the same system stepped in time", method="steps")[0]
        dev = float(np.max(np.abs(stepped - out) / np.abs(np.array([g_static["Gx"], g_static["Gy"]]))[:, :, None]))
        rec.validate("time stepping of the eddy currents against the exact modal solution", dev, 0.0, 3e-3,
                     f"largest difference of the gradient histories of both coils at four depths, as a fraction of the plateau; {info['loop_currents']} loop currents",
                     relative=False)
    for sub, keep_i in (("foil_only", 0), ("cubes_only", 1)):          # the sub-systems share the matrices
        o2, i2, _ = gradient_transient([bodies[keep_i]], f"{sub}, {n_c} cells per edge", matrices=blocks[keep_i])
        runs[(sub, n_c)] = (o2, i2)
    del blocks
for n_c, n_f in GRID["short"]:
    runs[("short", n_c)] = gradient_transient([foil_body(n_f), magnet_body(n_c, False)], f"foil {n_f} x {n_f} + shorted magnet, {n_c} cells per cube edge")[:2]
n_c, n_f = GRID["foil70"]
runs[("foil70", n_c)] = gradient_transient([foil_body(n_f, 70 * um), magnet_body(n_c, True)], f"70 um foil {n_f} x {n_f} + insulated cubes, {n_c} cells per edge")[:2]
for n_c, n_f in GRID["ins"]:
    runs[("foil_small", n_c)] = gradient_transient([foil_body(n_f, pitches=FOIL_SMALL)], f"35 um foil of {FOIL_SMALL[0]} x {FOIL_SMALL[1]} pitches alone, same cells as {n_f} x {n_f}")[:2]
runs.pop(("check", 0), None)

LABEL = {"ins": "35 um foil and insulated cubes (the design)", "short": "35 um foil and cubes shorted into one plate", "foil_only": "35 um foil alone",
         "cubes_only": "insulated cubes alone", "foil70": "70 um foil and insulated cubes",
         "foil_small": f"35 um foil alone, {FOIL_SMALL[0] * PITCH * 1e3:.1f} mm square"}
for key, lab in LABEL.items():
    ns = sorted(n for (k, n) in runs if k == key)
    g = runs[(key, ns[-1])][0] if len(ns) == 1 else richardson(runs[(key, ns[-2])][0], runs[(key, ns[-1])][0], ns[-2], ns[-1])
    hist[key] = g
    cases[lab] = dict(grids_cells_per_cube_edge=ns, extrapolated=len(ns) > 1, Gx=metrics(g[0], "Gx"), Gy=metrics(g[1], "Gy"),
                      modes={n: runs[(key, n)][1] for n in ns},
                      finest_grid_alone=dict(Gx=metrics(runs[(key, ns[-1])][0][0], "Gx"), Gy=metrics(runs[(key, ns[-1])][0][1], "Gy")) if len(ns) > 1 else None)
rec.output("gradient_cases", cases)
rec.output("wait_after_gradient_pulse_s", {lab: dict(to_1pct=max(r["time_after_pulse_to_below_1pct_s"] for nm in ("Gx", "Gy") for r in c[nm]),
                                                      to_0p1pct=max(r["time_after_pulse_to_below_0p1pct_s"] for nm in ("Gx", "Gy") for r in c[nm]))
                                                for lab, c in cases.items()})
rec.output("gradient_efficiency_static_T_per_m_per_A", {k: [abs(x) for x in v] for k, v in g_static.items()})
design = cases[LABEL["ins"]]
short = cases[LABEL["short"]]
for name, lim, req in (("Gx", GX_MIN, "REQ-GRD-001"), ("Gy", GY_MIN, "REQ-GRD-002")):
    for row, lm in zip(design[name], lim):
        rec.require(req, f"{name} efficiency at the end of the 300 us plateau at {row['depth_m'] * 1e3:.0f} mm, foil and insulated cubes in place",
                    row["efficiency_at_plateau_end_T_per_m_per_A"], "T/m/A", lm, ">=",
                    f"static value {row['efficiency_static_T_per_m_per_A'] * 1e3:.3f} mT/m/A; the eddy currents have decayed by then")
res_design = max(abs(r["residual_500us_after"]) for nm in ("Gx", "Gy") for r in design[nm])
res_short = max(abs(r["residual_500us_after"]) for nm in ("Gx", "Gy") for r in short[nm])
rec.require("REQ-GRD-005", "largest residual gradient 500 us after a pulse, both coils, four depths, 35 um foil and insulated cubes", res_design, "-",
            b["grad_residual_at_500us_max_fraction"], "<=", "fraction of the plateau")
rec.require("REQ-PLT-003", "the same residual if the cubes were shorted into one conducting plate (joints not insulating)", res_short, "-",
            b["grad_residual_at_500us_max_fraction"], "info", "comparison case: what the insulation of REQ-PLT-003 buys; perfect contact is the worst case")
rec.require("REQ-PLT-003", "largest residual gradient 100 us after a pulse with insulated cubes", max(abs(r["residual_100us_after"]) for nm in ("Gx", "Gy") for r in design[nm]), "-",
            None, "info", f"shorted: {max(abs(r['residual_100us_after']) for nm in ('Gx', 'Gy') for r in short[nm]):.4f}")
rec.require("REQ-RFC-003", "residual gradient of the 35 um foil alone 100 us after a pulse, Gx at 10 mm", cases[LABEL["foil_only"]]["Gx"][1]["residual_100us_after"], "-", None, "info",
            "the basis quotes -1.6 % from the two-dimensional model of an infinite sheet (imaging/s04)")
rec.require("REQ-RFC-003", f"the same for a foil of {FOIL_SMALL[0] * PITCH * 1e3:.1f} mm square (a design option: the basis gives no size for the foil)",
            cases[LABEL["foil_small"]]["Gx"][1]["residual_100us_after"], "-", None, "info",
            f"slowest mode {cases[LABEL['foil_small']]['modes'][max(cases[LABEL['foil_small']]['modes'])]['slowest_time_constant_s'] * 1e6:.1f} us against "
            f"{cases[LABEL['foil_only']]['modes'][max(cases[LABEL['foil_only']]['modes'])]['slowest_time_constant_s'] * 1e6:.1f} us for the foil of the plate's size")
rise_worst = max(r["rise_10_90_s"] for nm in ("Gx", "Gy") for r in design[nm])
rec.require("REQ-GRD-003", "slowest 10 to 90 % rise of the gradient in tissue for a 30 us current ramp (24 us from 10 to 90 %)", rise_worst, "s", None, "info",
            "REQ-GRD-003 limits the rise of the driver current (30 us); the foil and the cubes delay the field behind it")
rec.require("REQ-GRD-003", "lowest gradient at the end of the 30 us current ramp, as a fraction of the plateau", min(r["fraction_at_end_of_ramp"] for nm in ("Gx", "Gy") for r in design[nm]),
            "-", None, "info", f"time to 99 % of the plateau: up to {max(r['time_to_99pct_s'] for nm in ('Gx', 'Gy') for r in design[nm]) * 1e6:.0f} us after the start of the ramp")
rec.require("REQ-GRD-003", "encoding moment of one pulse relative to the static value, worst case", min(r["moment_fraction"] for nm in ("Gx", "Gy") for r in design[nm]), "-", None, "info",
            "the eddy currents delay the gradient but do not remove moment, if acquisition starts after they have decayed")

# driver voltage: inductance of the gradient coils (Neumann integral, trace as a filament of the trace's geometric mean distance)
TRACE_W, TRACE_T = 0.6 * mm, 70 * um
gmd = 0.2235 * (TRACE_W + TRACE_T)
drv = {}
for name, paths in (("Gx", gb.gx_paths(Z_BOARD)), ("Gy", gb.gy_paths(Z_BOARD))):
    pl = [na.resample(p, 1.0 * mm) for p in paths]
    ind = sum(na.neumann(pi, pj + (np.array([0.0, 0.0, gmd]) if i == j else 0.0)) for i, pi in enumerate(pl) for j, pj in enumerate(pl))
    length = sum(float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) for p in paths)
    res_dc = rf.RHO_CU * length / (TRACE_W * TRACE_T)
    drv[name] = dict(inductance_free_space_H=ind, resistance_ohm=res_dc, trace_length_m=length,
                     voltage_for_8A_in_30us_V=ind * I_GRAD / T_RISE + I_GRAD * res_dc)
rec.output("gradient_driver", dict(trace_width_m=TRACE_W, trace_copper_m=TRACE_T, coils=drv,
                                   note="trace section from the imaging memo (2 oz copper, 0.6 mm); the eddy currents lower the inductance during the ramp, so this is an upper bound"))
rec.require("REQ-GRD-003", "driver voltage needed for 8 A with 30 us edges, larger of the two coils", max(v["voltage_for_8A_in_30us_V"] for v in drv.values()), "V",
            b["grad_driver_voltage_min_V"], "<=", "the driver must supply at least grad_driver_voltage_min_V; inductance in free space plus the resistive drop")

# ================================================================== inputs from S03 (if present)
s03 = HERE.parent / "S03_rf_coil_fields" / "results.json"
S03 = json.loads(s03.read_text(encoding="utf-8")) if s03.exists() else None
if S03 is not None and "sheet_currents_at_10mm_station" in S03["outputs"]:
    sc = S03["outputs"]["sheet_currents_at_10mm_station"]
    r_k, k_foil = np.array(sc["foil_radius_m"]), np.array(sc["foil_A_per_m_per_A"])
    r_km, k_mag = np.array(sc["magnet_radius_m"]), np.array(sc["magnet_face_A_per_m_per_A"])
    coil_l = [s["L_H"] for s in S03["outputs"]["stations"]]
    coil_r = [s["R_total_ohm"] for s in S03["outputs"]["stations"]]
    dl_dh_s03 = S03["outputs"].get("dL_per_coil_to_foil_distance_H_per_m")
    rec.input("rf_sheet_currents_and_coil_values", dict(used="S03 results.json" + (" (quick run)" if S03["quick"] else ""), command=S03["command"], basis_sha256=S03["basis_sha256"],
                                                        outputs_sha256=hashlib.sha256(json.dumps(S03["outputs"], sort_keys=True).encode("utf-8")).hexdigest()),
              "studies/validation/S03_rf_coil_fields/results.json (the hash is of its 'outputs' block, which does not change between repeated runs)")
else:
    r_k = np.linspace(0.25 * mm, 57 * mm, 228)
    n_t = len(RADII)
    src_r, src_z = np.concatenate([RADII, RADII]), np.concatenate([np.full(n_t, Z_COIL), np.full(n_t, 2 * Z_FOIL_TOP - Z_COIL)])
    k_foil = np.abs(rf.fields(src_r, src_z, np.concatenate([np.ones(n_t), -np.ones(n_t)]).astype(complex), r_k, np.full(len(r_k), Z_FOIL_TOP))[1]) / MU0
    r_km, k_mag = r_k, 0.02 * k_foil
    coil_l, coil_r, dl_dh_s03 = [b["coil_inductance_H"]] * 4, [float(x) for x in b["coil_resistance_total_ohm"]], None
    rec.input("rf_sheet_currents_and_coil_values", "design basis values and image theory (no S03 results in this worktree)", "design_basis.yaml coil_*; K = 2 H_tangential of five filaments")

# ================================================================== B. what the foil keeps after an RF pulse
log("foil after an RF pulse")
edges = rf.graded_edges(26 * mm, math.sqrt(N_ALONG * N_ACROSS * PITCH**2 / math.pi), 0.5 * mm)
disc = rf.RingSystem([rf.filament_cells("coil", RADII, Z_COIL), rf.sheet_cells("foil", Z_FOIL_TOP - T_FOIL / 2, edges, lambda f: 1.0 / (SIG_CU * T_FOIL) + 0j)])
sl = disc.slices["foil"]
m_ff, r_ff = disc.M[sl, sl], 2 * np.pi * disc.r[sl] / (SIG_CU * T_FOIL * disc.du[sl])
lam_f, v_f = linalg.eigh(np.diag(r_ff), m_ff)
m_cf = disc.M[sl, :len(RADII)].sum(axis=1)                               # flux in each foil ring per ampere in the five turns
g_f = -(v_f.T @ m_cf)
bz_f = np.array([rf.fields(disc.r[sl], disc.z[sl], v_f[:, k].astype(complex), np.array([1e-9]), np.array([DEPTHS[1]]))[2][0].real for k in range(len(lam_f))])
i_st = 1                                                                 # 10 mm station
f0, i_pk, t_p = FREQS[i_st], b["rf_coil_peak_current_model_A"][i_st], b["rf_pulse_180_s"][i_st]
tau_c = 2 * coil_l[i_st] / coil_r[i_st]
dt_rf = 1.0 / (40 * f0)
t_rf = np.arange(0.0, t_p + 140 * us, dt_rf)
rf_res = {}
for ph0 in (0.0, 0.5 * math.pi):
    env = np.where(t_rf < t_p, 1 - np.exp(-t_rf / (tau_c / 2)), (1 - math.exp(-t_p / (tau_c / 2))) * np.exp(-(t_rf - t_p) / tau_c))
    cur = i_pk * env * np.sin(2 * math.pi * f0 * t_rf + ph0)
    cur[0] = 0.0
    di = np.diff(cur)
    a = np.zeros(len(lam_f))
    dec = np.exp(-lam_f * dt_rf)
    samples = {}
    marks = {int(round((t_p + x) / dt_rf)): x for x in (20 * us, 50 * us, 100 * us)}
    for n in range(len(di)):
        a = a * dec + g_f * di[n] * (1 - dec) / (lam_f * dt_rf)
        if n + 1 in marks:
            samples[marks[n + 1]] = float(a @ bz_f)
    rf_res[f"pulse_phase_{ph0:.2f}rad"] = {f"{x * 1e6:.0f}us_after_T": v for x, v in samples.items()}
b1_pk = i_pk * (S03["outputs"]["stations"][i_st]["b1_T_per_A"] if S03 else b["coil_b1_perp_per_ampere_min_T_per_A"][i_st])
worst_rf = max(abs(v) for d in rf_res.values() for v in d.values())
rec.output("foil_after_rf_pulse", dict(slowest_axisymmetric_foil_mode_s=float(1.0 / lam_f[0]), b1_peak_T=b1_pk, field_on_axis_at_10mm_T=rf_res,
                                       largest_over_b1_peak_20us_and_later=worst_rf / b1_pk, at_100us_over_b1_peak=max(abs(d["100us_after_T"]) for d in rf_res.values()) / b1_pk,
                                       b0_shift_from_perpendicular_field_at_20us_T=worst_rf**2 / (2 * b["plate_b0_on_axis_T"][i_st]),
                                       note="field of the foil currents on the axis at 10 mm depth after a 180 degree pulse; it includes the part that follows the ringing coil current"))
rec.require("REQ-RFC-003", "field left by the foil 100 us after an RF pulse, relative to the B1 amplitude (10 mm station)",
            max(abs(d["100us_after_T"]) for d in rf_res.values()) / b1_pk, "-", None, "info",
            "an RF burst has no low-frequency content, so the slow modes of the foil are not charged; the residue is perpendicular to B0")

# ================================================================== C. mechanics of the gradient board
log("board modes and Lorentz forces of the gradient pulse")
LX, LY = N_ALONG * PITCH, N_ACROSS * PITCH
n_fe = 24 if QUICK else 32
f_ss, _, _ = me.plate_modes(LX, LY, BOARD["thickness"], BOARD["young"], BOARD["poisson"], BOARD["density"], 4, "simple", n_fe)
rec.validate("fundamental bending mode of a simply supported plate (Morley elements)", float(f_ss[0]),
             float(me.simply_supported_frequency(LX, LY, BOARD["thickness"], BOARD["young"], BOARD["poisson"], BOARD["density"], 1, 1)), 2e-2,
             "f11 = (pi / 2)(1/a^2 + 1/b^2) sqrt(D / rho h)")
rec.validate("(2,2) bending mode of a simply supported plate", float(f_ss[3]),
             float(me.simply_supported_frequency(LX, LY, BOARD["thickness"], BOARD["young"], BOARD["poisson"], BOARD["density"], 2, 2)), 2e-2,
             "f22 = 4 f11")
N_MODES = 20 if QUICK else 60
# the time integration of the modes against the step response of a damped oscillator
f_chk, zeta_chk = np.array([260.0, 5.0e3, 5.0e5]), 0.01
t_chk = np.arange(0.0, 0.02, 2 * us)
q_chk = me.modal_response(f_chk, zeta_chk, np.ones(len(t_chk)), t_chk)
w_chk = 2 * np.pi * f_chk[None, :]
wd_chk = w_chk * math.sqrt(1 - zeta_chk**2)
q_ref = (1 - np.exp(-zeta_chk * w_chk * t_chk[:, None]) * (np.cos(wd_chk * t_chk[:, None]) + zeta_chk * w_chk / wd_chk * np.sin(wd_chk * t_chk[:, None]))) / w_chk**2
rec.validate("time integration of the modes: response to a force step", float(np.max(np.abs(q_chk - q_ref) * w_chk**2)), 0.0, 1e-6,
             "closed form (1 - exp(-zeta w t)(cos wd t + zeta w / wd sin wd t)) / w^2 for 260 Hz, 5 kHz and 0.5 MHz, damping ratio 0.01, steps of 2 us; "
             "largest difference in units of the static deflection 1 / w^2", relative=False)
# the whole chain (mode shapes, modal forces, time integration) against the static deflection of a plate under a uniform load
if abs(LX - LY) < 1e-12:
    f_st, sh_st, _ = me.plate_modes(LX, LY, BOARD["thickness"], BOARD["young"], BOARD["poisson"], BOARD["density"], N_MODES, "simple", n_fe)
    gl = (np.arange(40) + 0.5) / 40 * LX - LX / 2
    px_, py_ = np.meshgrid(gl, gl, indexing="ij")
    fk_st = sh_st(np.column_stack([px_.ravel(), py_.ravel()])).T @ np.full(px_.size, (LX / 40) ** 2)        # modal force of 1 Pa
    q_st = me.modal_response(f_st, 0.7, np.ones(len(t_chk)), t_chk)[-1] * fk_st
    d_plate = BOARD["young"] * BOARD["thickness"] ** 3 / (12 * (1 - BOARD["poisson"] ** 2))
    rec.validate("static deflection at the centre of a simply supported square plate under a uniform load, through the modal chain", float(q_st @ sh_st(np.zeros((1, 2)))[0]),
                 0.00406235 * LX**4 / d_plate, 2e-2,
                 f"Navier's series w = 0.004062 q a^4 / D; {N_MODES} modes, load of 1 Pa applied at 40 x 40 points, modes brought to rest with a damping ratio of 0.7")
rho_eff = BOARD["density"] + 8960.0 * (T_FOIL + 2 * 70 * um * 0.3) / BOARD["thickness"]        # foil and about 30 % trace cover on two layers
mid_a, vec = gb.subdivide(*gb.segments(gb.gx_paths(Z_BOARD)), 2 * mm)
mid_y, vec_y = gb.subdivide(*gb.segments(gb.gy_paths(Z_BOARD)), 2 * mm)
b_tr, b_try = PLATE.getB(mid_a), PLATE.getB(mid_y)
force = {"Gx": (mid_a, np.cross(vec, b_tr)), "Gy": (mid_y, np.cross(vec_y, b_try))}        # N per ampere on each piece of trace
# weight of the coil-to-foil distance in the coil inductance: dL = mu0 * integral K^2 dh dS (K: foil sheet current per ampere)
ang = (np.arange(48) + 0.5) * 2 * np.pi / 48
dr_k = np.gradient(r_k)
dl_dh_int = float(MU0 * np.sum(k_foil**2 * 2 * np.pi * r_k * dr_k))
if dl_dh_s03:
    rec.validate("sensitivity of the coil inductance to the foil distance: mu0 * integral of K^2 over the foil against the direct S03 value", dl_dh_int, dl_dh_s03, 3e-2,
                 "energy argument dL = mu0 K^2 dh dS, K from the S03 solution; direct value from two S03 solves with the foil moved by +-0.1 mm (independent method)")
dl_dh = dl_dh_s03 or dl_dh_int


def coil_weight_points(x0=0.0, y0=0.0):
    pr, pa = np.meshgrid(r_k, ang, indexing="ij")
    w = (k_foil**2 * r_k * dr_k)[:, None] * np.ones_like(pa) * (2 * np.pi / len(ang))
    return np.column_stack([(x0 + pr * np.cos(pa)).ravel(), (y0 + pr * np.sin(pa)).ravel()]), (MU0 * w).ravel()


t_m = np.arange(0.0, 0.06 if not QUICK else 0.02, 2 * us)
cur_m = I_GRAD * np.interp(t_m, T_KNOTS, I_KNOTS)
mech = {}
for support, foundation, zeta, label in (("free", 0.0, BOARD["loss_factor"] / 2, "board with foil loose on the magnet (free edges)"),
                                         ("simple", 0.0, BOARD["loss_factor"] / 2, "board with foil held at its edges only"),
                                         ("free", 3.0e9 / 0.1e-3, 0.05, "board bonded to the magnet face (0.1 mm epoxy bed)")):
    freqs, shapes, _ = me.plate_modes(LX, LY, BOARD["thickness"], BOARD["young"], BOARD["poisson"], rho_eff, N_MODES, support, n_fe, foundation)
    row = dict(first_modes_Hz=freqs[:6], highest_mode_Hz=float(freqs[-1]), damping_ratio=zeta)
    q_unit = me.modal_response(freqs, zeta, cur_m, t_m)                   # modal coordinates for a unit modal force per ampere
    for name, (pts, fv) in force.items():
        inside = (np.abs(pts[:, 0]) < LX / 2) & (np.abs(pts[:, 1]) < LY / 2)
        phi = shapes(pts[inside, :2])
        fk = phi.T @ fv[inside, 2]                                        # modal force per ampere
        q = q_unit * fk[None, :]
        after = t_m > T_END + 100 * us
        probe = np.array([[0.0, 0.0], [10 * mm, 0.0], [0.0, 15 * mm], [25 * mm, 20 * mm]])
        disp = q @ shapes(probe).T
        res = dict(total_normal_force_on_traces_N=float(np.sum(np.abs(fv[inside, 2])) * I_GRAD), net_normal_force_N=float(np.sum(fv[inside, 2]) * I_GRAD),
                   peak_displacement_m=float(np.abs(disp).max()), rms_displacement_during_echo_train_m=float(np.sqrt(np.mean(disp[after] ** 2))))
        for off_name, (x0, y0) in (("coil centred", (0.0, 0.0)), ("coil 1 mm off", (1 * mm, 1 * mm))):
            cp, cw = coil_weight_points(x0, y0)
            ok = (np.abs(cp[:, 0]) < LX / 2) & (np.abs(cp[:, 1]) < LY / 2)
            dl = q @ (shapes(cp[ok]).T @ cw[ok])                            # change of L (the foil moves towards +z: distance shrinks, L falls)
            rel = dl / coil_l[i_st]
            qc = 2 * math.pi * FREQS[i_st] * coil_l[i_st] / coil_r[i_st]
            res[off_name] = dict(peak_relative_inductance_change=float(np.abs(rel).max()), rms_relative_inductance_change_during_train=float(np.sqrt(np.mean(rel[after] ** 2))),
                                 peak_detuning_Hz_during_train=float(0.5 * FREQS[i_st] * np.abs(rel[after]).max()),
                                 peak_echo_phase_error_rad_during_train=float(qc * np.abs(rel[after]).max()))
        row[name] = res
    mech[label] = row
    if foundation:
        rec.validate("lowest mode of the free board on its elastic bed", float(freqs[0]), math.sqrt(foundation / (rho_eff * BOARD["thickness"])) / (2 * math.pi), 1e-3,
                     "rigid motion on the bed: f = sqrt(k / (rho h)) / 2 pi")
    log(f"  {label}: first mode {freqs[0]:.0f} Hz; Gx peak displacement {row['Gx']['peak_displacement_m'] * 1e6:.3f} um")
rec.output("board_mechanics", mech)
rec.output("coil_inductance_per_foil_distance_H_per_m", dict(from_foil_current_integral=dl_dh_int, from_S03_direct=dl_dh_s03))

# ================================================================== D. ultrasonic ringing at the Larmor frequency
log("magneto-acoustic ringing")
rg, ag = np.meshgrid(r_k, ang, indexing="ij")


def traction_integrals(radius, sheet_k, z_plane):
    """Integral over the plane of the squared Lorentz traction per ampere of coil current, split into
    the part normal to the plane (drives longitudinal waves) and the part in the plane (shear waves)."""
    pr, pa = np.meshgrid(radius, ang, indexing="ij")
    pts = np.column_stack([(pr * np.cos(pa)).ravel(), (pr * np.sin(pa)).ravel(), np.full(pr.size, z_plane)])
    bb = PLATE.getB(pts)
    kx, ky = -np.sin(pa).ravel(), np.cos(pa).ravel()                       # unit vector of the azimuthal current
    kk = np.repeat(sheet_k, len(ang))
    tz = kk * (kx * bb[:, 1] - ky * bb[:, 0])
    tin = kk * np.abs(bb[:, 2])
    da = np.repeat(radius * np.gradient(radius), len(ang)) * (2 * np.pi / len(ang))
    return float(np.sum(tz**2 * da)), float(np.sum(tin**2 * da)), float(np.abs(tz).max()), float(np.sqrt(np.mean(bb[:, 0] ** 2))), float(np.sqrt(np.mean(bb[:, 2] ** 2)))


pitch_t = float(RADII[1] - RADII[0])
r_w = np.linspace(RADII[0] - pitch_t / 2, RADII[-1] + pitch_t / 2, 46)
src_planes = {"foil": traction_integrals(r_k, k_foil, Z_FOIL_TOP), "magnet plating": traction_integrals(r_km, k_mag, Z_MAG + 20 * um),
              "winding (smeared over the turn pitch)": traction_integrals(r_w, np.full(len(r_w), 1.0 / pitch_t), Z_COIL)}
rec.output("lorentz_traction_per_ampere", {k: dict(normal_sq_integral_N2_per_A2_m2=v[0], in_plane_sq_integral_N2_per_A2_m2=v[1], peak_normal_traction_Pa_per_A=v[2],
                                                   rms_b0_along_T=v[3], rms_b0_normal_T=v[4]) for k, v in src_planes.items()})


# assembly: (layer between board and magnet, layer behind the magnet)
ASSEMBLIES = {"all layers bonded with epoxy": ("bond (epoxy)", "tray (plastic)"),
              "board on 0.1 mm of soft silicone": ("soft layer (silicone)", "tray (plastic)"),
              "board not bonded to the magnet (air gap)": (None, "tray (plastic)"),
              "bonded with epoxy, 2 mm lossy backing behind the magnet": ("bond (epoxy)", "lossy backing (loaded epoxy)"),
              "air gap and 2 mm lossy backing behind the magnet": (None, "lossy backing (loaded epoxy)")}


def stack(q_nd, assembly, wave="long"):
    bond, backing = assembly
    ci = 1 if wave == "long" else 2

    def lay(name, d, q=None):
        p = ACOUSTIC[name]
        return (name, d, p[0], p[ci], (q or p[3]) * (1.0 if wave == "long" else 0.5))
    layers = [lay("cover (polycarbonate)", b["head_cover_thickness_m"]), lay("former (filled epoxy)", abs(Z_COIL) - b["head_cover_thickness_m"]),
              lay("former (filled epoxy)", abs(Z_FOIL_TOP - Z_COIL)), lay("foil (copper)", T_FOIL), lay("board (glass epoxy)", BOARD["thickness"] - 0.1 * mm)]
    if bond:
        layers += [lay(bond, 0.1 * mm), lay("magnet (NdFeB)", CUBE, q_nd), lay(backing, 2 * mm)]
    return me.LayerStack(layers, z_front=1.5e6 if wave == "long" else 0.0, z_back=0.0)


def motional_impedance(f, q_nd, assembly):
    """Series impedance that the acoustic motion adds to the coil [ohm], f: array of frequencies.  The three
    source planes are added as if they were independent (their cross terms are left out)."""
    w = 2 * np.pi * np.asarray(f)
    z = np.zeros(w.shape, complex)
    for wave, col in (("long", 0), ("shear", 1)):
        st = stack(q_nd, assembly, wave)
        z += src_planes["winding (smeared over the turn pitch)"][col] * st.admittance(2, w)
        z += src_planes["foil"][col] * st.admittance(3, w)
        if assembly[0]:
            z += src_planes["magnet plating"][col] * st.admittance(6, w)
        else:                                                              # magnet on its own: free front face, source there
            ci = 1 if wave == "long" else 2
            qf = 1.0 if wave == "long" else 0.5
            p, pb = ACOUSTIC["magnet (NdFeB)"], ACOUSTIC[assembly[1]]
            alone = me.LayerStack([("magnet", CUBE, p[0], p[ci], q_nd * qf), ("backing", 2 * mm, pb[0], pb[ci], pb[3] * qf)], z_front=0.0, z_back=0.0)
            z += src_planes["magnet plating"][col] * alone.admittance(0, w)
    return z


# check of the plane-wave model and of the time-domain step: a free slab rings with tau = 2 Q / w
p_nd = ACOUSTIC["magnet (NdFeB)"]
f_res = 11 * p_nd[1] / (2 * CUBE)
slab = me.LayerStack([("slab", CUBE, p_nd[0], p_nd[1], 500.0)], z_front=0.0, z_back=0.0)
t_r, v_r, _ = me.ring_voltage(lambda f: slab.admittance(0, 2 * np.pi * f), f_res, 1.0, 20 * us, 1 * us, 1 * us)
i1, i2 = np.searchsorted(t_r, 40 * us), np.searchsorted(t_r, 120 * us)
tau_fit = (t_r[i2] - t_r[i1]) / math.log(v_r[i1] / v_r[i2])
rec.validate("ring-down of a free slab driven at a thickness resonance (plane-wave model, time domain)", float(tau_fit), 2 * 500.0 / (2 * math.pi * f_res), 2e-2,
             "tau = 2 Q / w for a resonance of quality factor Q; slab of 12.7 mm at its 11th thickness resonance")
fg = np.linspace(2.0e6, 3.2e6, 120001)
f_pk = fg[np.argmax(np.abs(slab.admittance(0, 2 * np.pi * fg)))]
rec.validate("thickness resonance of a free slab (plane-wave model)", float(f_pk), f_res, 1e-3, "f_n = n c / 2 d")

LIMIT = 0.6                  # residue allowed at the start of acquisition, in units of the rms noise of one echo (text of REQ-RFC-012; no key in the basis)
ring = {}
fig_ring = {}
summary = {}
for st_i, (f0, d) in enumerate(zip(FREQS, DEPTHS)):
    i_pk, t_p = b["rf_coil_peak_current_model_A"][st_i], b["rf_pulse_180_s"][st_i]
    tau_c = 2 * coil_l[st_i] / coil_r[st_i]
    t_acq = b["seq_echo_spacing_s"][st_i] - t_p - 2 * b["rf_dead_time_passive_s"][st_i]
    e_noise = math.sqrt(4 * KB * 300.0 * coil_r[st_i] / t_acq)
    t_dead = b["rf_dead_time_passive_s"][st_i]
    # ring-down of the tank itself as an EMF in series with the coil: I R exp(-t / tau) from the end of the pulse (tank voltage / Q)
    emf_coil_dead = i_pk * (1 - math.exp(-t_p / (tau_c / 2))) * coil_r[st_i] * math.exp(-t_dead / tau_c)
    t_coil_clear = max(0.0, tau_c * math.log(i_pk * (1 - math.exp(-t_p / (tau_c / 2))) * coil_r[st_i] / (LIMIT * e_noise)))
    row = dict(f_Hz=f0, coil_ring_down_time_constant_s=tau_c, acquisition_window_s=t_acq, noise_emf_rms_of_one_echo_V=e_noise, dead_time_basis_s=t_dead,
               coil_ring_down_emf_at_basis_dead_time_over_noise=emf_coil_dead / e_noise, coil_ring_down_alone_time_to_fall_below_0p6_noise_s=t_coil_clear)
    for label, bond in ASSEMBLIES.items():
        for q_nd in Q_NDFEB_RANGE:
            # the depth is set by the frequency, so a station can fall on a resonance of the stack: also put the carrier on the
            # sharpest resonance within +-100 kHz (half the spacing of the thickness resonances of a cube)
            fb = np.linspace(f0 - 100e3, f0 + 100e3, 8001)
            zb = motional_impedance(fb, q_nd, bond)
            sharp = np.abs(zb - uniform_filter1d(zb.real, 161) - 1j * uniform_filter1d(zb.imag, 161))[80:-80]
            f_sharp = float(fb[80 + int(np.argmax(sharp))])
            res = {}
            for tag, fc in (("at the Larmor frequency", f0), ("carrier on the sharpest resonance within +-100 kHz", f_sharp)):
                t_r, v_r, i_r = me.ring_voltage(lambda f, q=q_nd, bd=bond: motional_impedance(f, q, bd), fc, i_pk, t_p, tau_c / 2, tau_c)
                above = np.flatnonzero(v_r > LIMIT * e_noise)
                t_clear = float(t_r[above[-1]]) if len(above) else 0.0
                # the criterion of the basis is for everything that is left of the pulse: add the ring-down of the tank (same carrier,
                # phase unknown: amplitudes added, the upper bound)
                both = v_r + i_r * coil_r[st_i]
                above = np.flatnonzero(both > LIMIT * e_noise)
                t_clear_both = float(t_r[above[-1]]) if len(above) else 0.0
                emf_dead = float(np.interp(t_dead, t_r, v_r))
                res[tag] = dict(carrier_Hz=fc, motional_resistance_ohm=float(motional_impedance(np.array([fc]), q_nd, bond)[0].real),
                                emf_at_pulse_end_V=float(v_r[0]), emf_at_basis_dead_time_V=emf_dead,
                                emf_at_basis_dead_time_over_noise=emf_dead / e_noise, emf_at_basis_dead_time_over_limit=emf_dead / (LIMIT * e_noise),
                                time_to_fall_below_0p6_noise_s=t_clear,
                                with_coil_ring_down_at_basis_dead_time_over_noise=float(np.interp(t_dead, t_r, both) / e_noise),
                                with_coil_ring_down_time_to_fall_below_0p6_noise_s=t_clear_both,
                                added_dead_time_s=max(0.0, t_clear_both - t_dead), added_dead_time_acoustic_alone_s=max(0.0, t_clear - t_dead))
                key = f"{label}, magnet Q {q_nd:.0f}"
                sm = summary.setdefault(key, dict(largest_emf_over_noise_at_basis_dead_time=0.0, largest_emf_over_limit_at_basis_dead_time=0.0,
                                                  largest_with_coil_ring_down_over_noise_at_basis_dead_time=0.0, longest_time_to_fall_below_0p6_noise_s=0.0,
                                                  longest_time_with_coil_ring_down_s=0.0, largest_added_dead_time_s=0.0))
                for k_sm, k_res in (("largest_emf_over_noise_at_basis_dead_time", "emf_at_basis_dead_time_over_noise"),
                                    ("largest_emf_over_limit_at_basis_dead_time", "emf_at_basis_dead_time_over_limit"),
                                    ("largest_with_coil_ring_down_over_noise_at_basis_dead_time", "with_coil_ring_down_at_basis_dead_time_over_noise"),
                                    ("longest_time_to_fall_below_0p6_noise_s", "time_to_fall_below_0p6_noise_s"),
                                    ("longest_time_with_coil_ring_down_s", "with_coil_ring_down_time_to_fall_below_0p6_noise_s"),
                                    ("largest_added_dead_time_s", "added_dead_time_s")):
                    sm[k_sm] = max(sm[k_sm], res[tag][k_res])
                if st_i == 0 and q_nd == Q_NDFEB_RANGE[2] and tag.startswith("carrier"):
                    fig_ring[f"{label}, magnet Q {q_nd:.0f}"] = (t_r, v_r, e_noise, t_dead)
            row[f"{label}, magnet Q {q_nd:.0f}"] = res
    ring[f"{d * 1e3:.0f} mm"] = row
rec.output("ultrasonic_ringing", ring)
rec.output("ultrasonic_ringing_worst_of_all_stations", summary)
rec.output("added_dead_time_s", dict(worst_of_all_cases=max(v["largest_added_dead_time_s"] for v in summary.values()),
                                     largest_emf_over_noise_at_basis_dead_time=max(v["largest_emf_over_noise_at_basis_dead_time"] for v in summary.values()),
                                     largest_emf_over_limit_at_basis_dead_time=max(v["largest_emf_over_limit_at_basis_dead_time"] for v in summary.values()),
                                     limit_in_units_of_the_noise_of_one_echo=LIMIT,
                                     note="acoustic EMF plus the ring-down of the tank (amplitudes added) against 0.6 x the noise of one echo; the time beyond the "
                                          "dead time of the basis. Order of magnitude: the acoustic inputs are unverified"))

# ================================================================== figures
log("figures")
fig, axs = plt.subplots(1, 3, figsize=(15, 4.0))
for ax, (ci, name, k) in zip(axs[:2], ((0, "Gx", 1), (1, "Gy", 1))):
    for key, lab in LABEL.items():
        ax.plot(TT / us, hist[key][ci, k] / g_static[name][k], label=lab)
    ax.plot(TT / us, CUR, "k:", label="current")
    ax.set(xlim=(0, 600), xlabel="time (us)", ylabel="gradient / static plateau", title=f"{name} at 10 mm depth, 8 A pulse with 30 us edges")
    ax.legend(fontsize=6)
ax = axs[2]
for key, lab in LABEL.items():
    ax.semilogy((TT - T_END) / us, np.abs(hist[key][0, 3] / g_static["Gx"][3]) + 1e-9, label=lab)
ax.axhline(b["grad_residual_at_500us_max_fraction"], color="k", ls="--", lw=0.8)
ax.axvline(500, color="k", ls=":", lw=0.8)
ax.set(xlim=(0, 600), ylim=(1e-6, 1.5), xlabel="time after the end of the pulse (us)", ylabel="|residual gradient| / plateau", title="Gx at 20 mm depth; limit 2 % at 500 us")
ax.legend(fontsize=6)
fig.tight_layout()
fig.savefig(HERE / "gradient_eddy_response.png", dpi=100)
plt.close(fig)
rec.figure("gradient_eddy_response.png")

fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))
ax = axs[0]
for lab, (t_r, v_r, e_n, t_d) in fig_ring.items():
    ax.semilogy(t_r / us, v_r, label=lab)
if fig_ring:
    ax.axhline(0.6 * e_n, color="k", ls="--", lw=0.8)
    ax.axvline(t_d / us, color="k", ls=":", lw=0.8)
ax.set(xlim=(0, 600), ylim=(1e-13, 1e-2), xlabel="time after the end of the 180 degree pulse (us)", ylabel="acoustic EMF in series with the coil (V)",
       title="5 mm station, carrier on a resonance; dashed: 0.6 x noise")
ax.legend(fontsize=6)
ax = axs[1]
fb = np.linspace(2.0e6, 3.2e6, 6001)
for lab in list(ASSEMBLIES)[:3]:
    ax.semilogy(fb / 1e6, np.abs(motional_impedance(fb, Q_NDFEB_RANGE[1], ASSEMBLIES[lab])), label=lab + ", magnet Q 1000")
for f0 in FREQS:
    ax.axvline(f0 / 1e6, color="k", ls=":", lw=0.6)
ax.set(xlabel="frequency (MHz)", ylabel="|motional impedance| (ohm)", title="impedance added by the motion; stations dotted")
ax.legend(fontsize=6)
fig.tight_layout()
fig.savefig(HERE / "ultrasonic_ringing.png", dpi=100)
plt.close(fig)
rec.figure("ultrasonic_ringing.png")

rec.note("Evidence class of every output: model (this script) with the inputs listed; the acoustic properties and the board properties are engineering estimates that were not checked "
         "in a source, so part D gives orders of magnitude and a ranking of assemblies, not numbers to design to. Nothing was built or measured.")
rec.note(f"Part A: the cube plating (about 18 um of Ni-Cu-Ni, 600 S per square) is left out against the bulk of the cube ({CUBE / RHO_NDFEB:.0f} S per square) for gradient pulses; "
         "the cube lattice uses a 12.75 mm cell for the 12.7 mm cube.")
rec.note("Part D is one-dimensional (plane waves along the axis) and takes the winding as a current sheet; a wire of 1 mm in filled epoxy scatters, so the winding term is an upper bound.")
rec.write()
log("done")
