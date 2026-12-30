"""S03 - RF coil of the head with real conductors: L, R, Q, B1, SAR, body current, screen, Litz.

The wound 5-turn coil is solved in its real stack (solid round wire with skin and proximity effect,
the 35 um copper foil, the plated magnet face, tissue) by an axisymmetric integral method
(rflib.RingSystem).  The parts that are not axisymmetric are treated by their own models: the
slotted electrostatic screen (eslib), the real spiral with its lead-out and the coupling to the
gradient board (nonaxi).  Every solver is checked against a closed form before it is used.

Run:   python studies/validation/S03_rf_coil_fields/run.py [--quick]
       (about 4 minutes on two threads of a free machine and 2.2 GB, so through the queue; --quick 25 to 60 s with coarser meshes)
Writes results.json and the figures next to this file.  Nothing here has been built or measured.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402,F401
from scipy import special  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "S05_eddy_ringing"))
import eslib as es  # noqa: E402
import gradboard as gb  # noqa: E402
import nonaxi as na  # noqa: E402
import rflib as rf  # noqa: E402
from vp import Record, basis  # noqa: E402

mm, um = 1e-3, 1e-6
MU0 = rf.MU0
QUICK = "--quick" in sys.argv
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f} s] {msg}", flush=True)


b = basis()
rec = Record("S03", "RF coil with real conductors: L, R, Q, B1 map, SAR, screen, capacitive current, Litz rule", __file__, quick=QUICK)

# ------------------------------------------------------------------ geometry and operating points (design basis)
N_TURNS = int(b["coil_turns_count"])
RADII = np.linspace(b["coil_radius_inner_m"], b["coil_radius_outer_m"], N_TURNS)
D_WIRE = b["coil_wire_diameter_m"]
Z_COIL = -b["coil_wire_centre_to_skin_m"]
COVER = b["head_cover_thickness_m"]
T_FOIL = b["rf_shield_copper_thickness_min_m"]
Z_FOIL_TOP = Z_COIL - b["rf_shield_behind_coil_m"]
Z_MAG = -b["plate_face_to_skin_m"]
Z_BOARD = -b["grad_board_behind_skin_m"]
FREQS = [float(x) for x in b["plate_larmor_Hz"]]
DEPTHS = [float(x) for x in b["plate_depth_m"]]
B1_MIN = [float(x) for x in b["coil_b1_perp_per_ampere_min_T_per_A"]]
V_TANK = [float(x) for x in b["rf_tank_voltage_model_V"]]
R_EQ = math.sqrt(b["plate_outline_m"][0] * b["plate_outline_m"][1] / math.pi)     # disc of the plate's area

# inputs that the design basis does not hold
SIG_CU = 1.0 / rf.RHO_CU
RHO_NDFEB = 1.4e-6
SIG_NI = 1.43e7
PLATING = [(SIG_NI, 1.0, 5 * um), (SIG_CU, 1.0, 8 * um), (SIG_NI, 1.0, 5 * um)]      # Ni-Cu-Ni
Q_CAP, R_LEAD = 2000.0, 0.010
SIG_MUSCLE, SIG_SKIN, SIG_FAT = 0.55, 0.20, 0.03
TISSUE_UNIFORM = [(1.0, SIG_MUSCLE)]
TISSUE_LAYERED = [(1.5 * mm, SIG_SKIN), (3.0 * mm, SIG_FAT), (1.0, SIG_MUSCLE)]
EPS_COVER, EPS_FORMER = 3.0, 4.5
LITZ = dict(turns=10, r_out=18 * mm, pitch=1.2 * mm, strands=420, d_strand=32 * um, d_bundle=1.0 * mm, lay=1.03)
Z_COMB = -(COVER - 0.08 * mm)            # copper of the screen: flex on the inside of the cover, 0.08 mm above the wire
COARSE_COMB = dict(pitch_m=2.0 * mm, finger_m=1.8 * mm, copper_m=35 * um)
R_FOIL_SMALL = dict(covers_the_gradient_windings=6 * b["plate_pitch_m"] / math.sqrt(math.pi), just_beyond_the_winding=22 * mm)

rec.input("coil", dict(turns=N_TURNS, radii_m=RADII, wire_diameter_m=D_WIRE, z_wire_m=Z_COIL), "design_basis.yaml coil_*")
rec.input("stack", dict(z_foil_top_m=Z_FOIL_TOP, foil_thickness_m=T_FOIL, z_magnet_face_m=Z_MAG, z_gradient_board_m=Z_BOARD, cover_m=COVER),
          "design_basis.yaml rf_shield_*, plate_face_to_skin_m, grad_board_behind_skin_m, head_cover_thickness_m")
rec.input("stations", dict(depth_m=DEPTHS, larmor_Hz=FREQS, tank_voltage_peak_V=V_TANK), "design_basis.yaml plate_depth_m, plate_larmor_Hz, rf_tank_voltage_model_V")
rec.input("foil_and_plate_radius_m", R_EQ, "disc with the area of plate_outline_m (the basis gives no size for the foil): modelling decision")
rec.input("copper_resistivity_ohm_m", rf.RHO_CU, "annealed copper at 20 C, the value of the panel's calculator (imaging/sslib.py)")
rec.input("ndfeb_resistivity_ohm_m", RHO_NDFEB, "literature via the imaging memo (N52 data sheet 130 to 150 uohm cm); supplier data sheets give 1.1 to 1.7 uohm m")
rec.input("plating_layers_sigma_mur_thickness", PLATING,
          "engineering estimate, UNVERIFIED: Ni 5 um / Cu 8 um / Ni 5 um, nickel 1.43e7 S/m, relative permeability 1 "
          "(the nickel is saturated by the magnet; a value of 10 is run as a sensitivity)")
rec.input("tank_loss_estimate", dict(capacitor_q=Q_CAP, joints_and_leads_ohm=R_LEAD), "engineering estimate of the panel (imaging/sslib.py resistances); kept so that Q compares with the basis")
rec.input("tissue_conductivity_S_per_m", dict(muscle=SIG_MUSCLE, skin=SIG_SKIN, fat=SIG_FAT, layered=TISSUE_LAYERED),
          "values of the panel's calculator (imaging/sslib.py TISSUES), engineering estimates at 2 to 3 MHz; uniform muscle is the worst case")
rec.input("relative_permittivity", dict(cover=EPS_COVER, former=EPS_FORMER), "engineering estimate: polycarbonate 3.0 (system memo 4.9), filled epoxy 4.5")
rec.input("litz_coil", LITZ, "the verifier's 10-turn single-layer coil (studies/design_basis/_verify_imaging/v05_receive): 420 x 32 um, bundle 1.0 mm, radii 7.2 to 18 mm")
rec.input("screen_comb_coarse", COARSE_COMB, "the system memo (docs/design-basis/research/system.md) says only '35 um copper comb on polyimide, one ground point, "
          "slots at <= 2 mm pitch'; the finger width of 1.8 mm (slots of 0.2 mm) is an assumption of this study, so this comb is the coarse end of that wording")
rec.input("foil_radius_variants_m", R_FOIL_SMALL, "design options of this study: disc of the area of a square of six cube pitches (76.5 mm, the smallest that covers the "
          "gradient windings), and a disc that ends 4 mm outside the outer turn; the basis gives no size for the foil")
rec.input("screen_position_m", Z_COMB, "modelling decision: the basis leaves no room for the screen (wire top and cover both end 0.7 mm behind the skin); "
          "the copper is taken 0.08 mm above the wire, inside the 0.7 mm of the cover")

MESH = dict(h0=0.35, growth=1.3, aspect=1.6) if QUICK else dict(h0=0.25, growth=1.25, aspect=1.5)
SHEET_STEP = 0.5 * mm if QUICK else 0.25 * mm
TIS_GRID = dict(n_r=90 if QUICK else 150, n_z=80 if QUICK else 130, cube_step=1.0 * mm if QUICK else 0.5 * mm)
DELTA_MIN = rf.skin_depth(max(FREQS))
F_REF = FREQS[1]                                    # 10 mm station
rec.input("mesh", dict(wire_layer_over_skin_depth=MESH["h0"], growth=MESH["growth"], aspect=MESH["aspect"], sheet_step_m=SHEET_STEP,
                       skin_depth_m=[rf.skin_depth(f) for f in FREQS]), "this study")

# ================================================================== 1. solver checks
log("solver checks")
A_BIG, RW = 50 * mm, 0.5 * D_WIRE
one = rf.RingSystem([rf.wire_cells("w", A_BIG, 0.0, RW, rf.skin_depth(F_REF), 0, **MESH)])
s1 = one.solve(F_REF)
rec.validate("inductance of a circular loop of round wire, solved cross-section", s1["L"], rf.loop_self_inductance(A_BIG, RW, F_REF), 5e-3,
             "mu0 a (ln(8a/rw) - 2) plus the internal part of the Bessel solution; loop 50 mm, wire 1.0 mm, 2.70 MHz")
rec.validate("AC resistance of an isolated round wire", s1["R"] / (2 * math.pi * A_BIG), rf.wire_z_per_m(D_WIRE, F_REF).real, 1e-2,
             "Bessel solution Re[k rho J0(ka) / (2 pi a J1(ka))]; a / delta = 12.4")
rec.validate("power balance of the solve", sum(s1["R_parts"].values()), s1["R"], 1e-9, "sum of I^2 R over the cells equals Re(V I*)")

a_m, d_m = A_BIG, 2 * b["rf_shield_behind_coil_m"]
two = rf.RingSystem([rf.wire_cells("w0", a_m, 0.0, RW, rf.skin_depth(F_REF), 0, **MESH), rf.wire_cells("w1", a_m, -d_m, RW, rf.skin_depth(F_REF), 1, **MESH)])
s2 = two.solve(F_REF, turn_currents={1: 0.0})
m12 = (s2["V_turns"][1]).imag / (2 * math.pi * F_REF)
rec.validate("mutual inductance of two coaxial wire loops, solved cross-sections", m12, float(rf.ring_mutual(a_m, 0.0, a_m, -d_m)), 5e-3,
             "Maxwell's formula for coaxial circles (radius 50 mm, 9 mm apart: the distance of the coil to its image); second loop open")

h_src = 10 * mm
prox = rf.RingSystem([rf.wire_cells("w", A_BIG, 0.0, RW, rf.skin_depth(F_REF), 0, **MESH),
                      rf.Cells("src", "source", np.array([A_BIG, A_BIG]), np.array([h_src, -h_src]), np.full(2, 1e-9), np.full(2, 1e-9), np.zeros(2),
                               conductor=np.array([1, 1]), share=np.array([1.0, -1.0]))])
s3 = prox.solve(F_REF, turn_currents={0: 0.0})
h0 = abs(rf.fields(np.array([A_BIG, A_BIG]), np.array([h_src, -h_src]), np.array([1.0, -1.0]), np.array([A_BIG]), np.array([0.0]))[1][0]) / MU0
rec.validate("proximity loss of a round wire in a transverse field", s3["R_parts"]["w"] / 2 / (2 * math.pi * A_BIG),
             2 * math.pi * rf.RHO_CU * h0**2 * rf.wire_prox_factor(D_WIRE, F_REF), 2e-2,
             "Bessel solution P' = 2 pi rho H0^2 Re[-ka J1(ka)/J0(ka)]; wire with no net current between two opposite filaments")

# two close wire loops with opposite currents: the solved surface currents against the exact solution for two cylinders
# (bipolar coordinates): outside, perfectly conducting cylinders of radius a at distance D act as two filaments at
# +-sqrt(D^2 / 4 - a^2), and L' = (mu0 / pi) acosh(D / 2a); the skin depth moves the surface inwards by delta / 2
D_PAIR, R_PAIR = float(RADII[1] - RADII[0]), 0.5
pair = rf.RingSystem([rf.wire_cells("w0", R_PAIR, 0.5 * D_PAIR, RW, rf.skin_depth(F_REF), 0, **MESH),
                      rf.wire_cells("w1", R_PAIR, -0.5 * D_PAIR, RW, rf.skin_depth(F_REF), 1, **MESH)])
s4 = pair.solve(F_REF, turn_currents={1: -1.0})
a_eq = RW - 0.5 * rf.skin_depth(F_REF)
s_eq = math.sqrt(0.25 * D_PAIR**2 - a_eq**2)
rec.validate("inductance of two close wire loops with opposite currents (proximity effect)", (s4["V_turns"][0] - s4["V_turns"][1]).imag / (2 * math.pi * F_REF),
             2 * math.pi * R_PAIR * MU0 / math.pi * math.acosh(D_PAIR / (2 * a_eq)), 5e-3,
             "two-cylinder solution L' = (mu0 / pi) acosh(D / 2a) with a reduced by half a skin depth; wires 1.0 mm at the turn pitch of 2.25 mm, loops of 0.5 m radius")
pr, pz = R_PAIR + np.array([6.0, 2.0, -5.0, 0.0]) * mm, np.array([4.0, 3.0, -8.0, 10.0]) * mm


def b_abs(rs, zs, cur):
    _, br_, bz_ = rf.fields(rs, zs, cur, pr, pz)
    return np.hypot(np.abs(br_), np.abs(bz_))


b_pair = b_abs(pair.r, pair.z, s4["I"])
b_two = b_abs(np.full(2, R_PAIR), np.array([s_eq, -s_eq]), np.array([1.0 + 0j, -1.0]))
b_ctr = b_abs(np.full(2, R_PAIR), 0.5 * D_PAIR * np.array([1.0, -1.0]), np.array([1.0 + 0j, -1.0]))
worst = int(np.argmax(np.abs(b_pair / b_two - 1)))
rec.validate("field outside two close wires with opposite currents (shift of the current by the proximity effect)", b_pair[worst], b_two[worst], 5e-3,
             "two-cylinder solution: the field outside is that of two filaments at +-sqrt(D^2 / 4 - a^2); four points 3 to 10 mm from the wires (worst); "
             f"filaments at the wire centres would be {(b_ctr / b_two - 1).min() * 100:.0f} to {(b_ctr / b_two - 1).max() * 100:.0f} % off")

a_f, h_f = float(RADII[2]), b["rf_shield_behind_coil_m"]
edges_chk = rf.graded_edges(30 * mm, 0.30, SHEET_STEP)
fil = rf.filament_cells("fil", [a_f], 0.0)
free = rf.RingSystem([fil]).solve(F_REF)
pec = rf.RingSystem([fil, rf.sheet_cells("sh", -h_f, edges_chk, lambda f: 1e-12 + 0j)])
sp = pec.solve(F_REF)
zpts = np.array(DEPTHS) - Z_COIL
bz_pec = pec.b_field(sp["I"], np.full(4, 1e-9), zpts)[1].real
bz_img = MU0 * a_f**2 / 2 * ((a_f**2 + zpts**2) ** -1.5 - (a_f**2 + (zpts + 2 * h_f) ** 2) ** -1.5)
worst = int(np.argmax(np.abs(bz_pec / bz_img - 1)))
rec.validate("field of a loop over a perfectly conducting plane", bz_pec[worst], bz_img[worst], 5e-3,
             "image method, on the axis at the four depth stations (worst of four); plane = disc of 0.3 m radius with zero sheet impedance")
rec.validate("inductance change of a loop over a perfectly conducting plane", sp["L"] - free["L"], -float(rf.ring_mutual(a_f, 0.0, a_f, -2 * h_f)), 5e-3,
             "minus the mutual inductance to the image loop")
foil_chk = rf.RingSystem([fil, rf.sheet_cells("sh", -h_f - T_FOIL / 2, edges_chk, lambda f: rf.sheet_impedance_thin(f, SIG_CU, T_FOIL),
                                               lambda f: rf.sheet_odd_resistance(f, SIG_CU, T_FOIL))])
sf = foil_chk.solve(F_REF)
dd = rf.dodd_deeds_delta_z(a_f, h_f, F_REF, SIG_CU, T_FOIL)
rec.validate("resistance reflected by a 35 um copper foil into a loop 4.5 mm above it", sf["R"] - free["R"], dd.real, 1e-2,
             "Dodd and Deeds (1968) integral for a filament over an infinite slab of finite thickness, 2.70 MHz")
rec.validate("reactance change by the 35 um foil", (sf["Z"] - free["Z"]).imag, dd.imag, 5e-3, "the same integral")
thick_chk = rf.RingSystem([fil, rf.sheet_cells("sh", -h_f, edges_chk, lambda f: rf.surface_impedance_layers(f, [(SIG_CU, 1.0, 1.0)]))])
st_ = thick_chk.solve(F_REF)
dd_thick = rf.dodd_deeds_delta_z(a_f, h_f, F_REF, SIG_CU, 5 * mm)
rec.validate("resistance reflected by thick copper, as a sheet with the surface impedance of a half space", st_["R"] - free["R"], dd_thick.real, 1e-2,
             "Dodd and Deeds integral for a 5 mm slab; this is the model of the 'thick copper' comparison (REQ-RFC-003)")
rec.validate("reactance change by thick copper", (st_["Z"] - free["Z"]).imag, dd_thick.imag, 5e-3, "the same integral")
h_mag = abs(Z_MAG - Z_COIL)
STACK_MAG = PLATING + [(1.0 / RHO_NDFEB, 1.05, 1.0)]
mag_chk = rf.RingSystem([fil, rf.sheet_cells("sh", -h_mag, edges_chk, lambda f: rf.surface_impedance_layers(f, STACK_MAG))])
sm_ = mag_chk.solve(F_REF)
dd_mag = rf.dodd_deeds_delta_z(a_f, h_mag, F_REF, layers=STACK_MAG)
k_id = np.linspace(1e-3, 8000.0, 4001)
rec.validate("reflection coefficient of a layered half space, for one slab in free space", float(np.max(np.abs(
    rf.layered_reflection(k_id, F_REF, [(SIG_CU, 1.0, T_FOIL), (0.0, 1.0, 1.0)]) - rf.slab_reflection(k_id, F_REF, SIG_CU, T_FOIL)))), 0.0, 1e-12,
    "the slab formula of Dodd and Deeds (largest difference over lateral wave numbers up to 8000 / m)", relative=False)
rec.validate("resistance reflected by the plated magnet face (Ni-Cu-Ni on NdFeB), as a sheet with the surface impedance of the layers", sm_["R"] - free["R"], dd_mag.real, 1e-2,
             "Dodd and Deeds integral with the reflection coefficient of a layered half space (derived in rflib.layered_reflection), exact in the lateral wave number; "
             "loop 5.8 mm above the face (the cases without foil)")
rec.validate("reactance change by the plated magnet face", (sm_["Z"] - free["Z"]).imag, dd_mag.imag, 5e-3, "the same integral")
f_lo = 10.0
lo = rf.RingSystem([fil, rf.sheet_cells("sh", -h_f, edges_chk, lambda f: 1.0 / (SIG_CU * T_FOIL) + 0j)])
slo, flo = lo.solve(f_lo), rf.RingSystem([fil]).solve(f_lo)
rr = np.linspace(1e-6, 0.30, 300001)
a_fil = rf.ring_field(rr, -h_f, a_f, 0.0)[0]
rec.validate("loss of a loop over a thin sheet in the resistance-limited limit", slo["R"] - flo["R"],
             SIG_CU * T_FOIL * (2 * math.pi * f_lo) ** 2 * float(np.trapezoid(a_fil**2 * 2 * math.pi * rr, rr)), 5e-3,
             "closed form R = sigma t w^2 * integral of |A_phi|^2 over the sheet, A_phi of the filament by elliptic integrals; 10 Hz")

k_q = np.linspace(1e-2, 60.0 / abs(Z_COIL), 400001)
ref_body = math.pi * MU0**2 * a_f**2 / 4 * float(np.trapezoid(special.jv(1, k_q * a_f) ** 2 * np.exp(-2 * k_q * abs(Z_COIL)) / k_q**2, k_q))
tb = rf.tissue_loss_and_sar((np.array([a_f]), np.array([Z_COIL]), np.array([1.0 + 0j])), F_REF, [(1.0, 1.0)])
rec.validate("tissue loss integral of a loop 1.2 mm above a conducting half space", tb["R"] / (2 * math.pi * F_REF) ** 2, ref_body, 1e-2,
             "spectral closed form (pi mu0^2 a^2 / 4) * integral of J1(ka)^2 exp(-2kh) / k^2 dk; mu0^2 a^3 / 3 at zero lift")

w_lay = special.jv(1, k_q * a_f) ** 2 * np.exp(-2 * k_q * abs(Z_COIL)) / k_q**2 * (0.2 + 0.8 * np.exp(-2 * k_q * 3 * mm))
tl = rf.tissue_loss_and_sar((np.array([a_f]), np.array([Z_COIL]), np.array([1.0 + 0j])), F_REF, [(3 * mm, 0.2), (1.0, 1.0)])
rec.validate("tissue loss integral with a 3 mm layer of one fifth of the conductivity on top (layered tissue)", tl["R"] / (2 * math.pi * F_REF) ** 2,
             math.pi * MU0**2 * a_f**2 / 4 * float(np.trapezoid(w_lay, k_q)), 1e-2,
             "the same spectral form with the weight sigma_1 (1 - exp(-2kd)) + sigma_2 exp(-2kd) under the integral")
# SAR of one filament loop on the production grid: the point value and the 10 g cube against Maxwell's A_phi integrated directly


def a_phi_maxwell(r, z, a, zc):
    k2 = 4 * a * r / ((a + r) ** 2 + (z - zc) ** 2)
    return MU0 / (np.pi * np.sqrt(k2)) * np.sqrt(a / r) * ((1 - k2 / 2) * special.ellipk(k2) - special.ellipe(k2))


RHO_TISSUE = 1050.0
ts = rf.tissue_loss_and_sar((np.array([a_f]), np.array([Z_COIL]), np.array([1.0 + 0j])), F_REF, [(1.0, SIG_MUSCLE)], rho_tissue=RHO_TISSUE, **TIS_GRID)
i_pt = int(np.argmin(np.abs(ts["r"] - a_f)))
k_b = np.linspace(0.0, 40.0 / (ts["z"][0] - Z_COIL), 400001)
a_bessel = 0.5 * MU0 * a_f * float(np.trapezoid(special.jv(1, k_b * a_f) * special.jv(1, k_b * ts["r"][i_pt]) * np.exp(-k_b * (ts["z"][0] - Z_COIL)), k_b))
rec.validate("point SAR per ampere (rms) squared under a filament loop", float(ts["map"][i_pt, 0]),
             float(SIG_MUSCLE * (2 * math.pi * F_REF) ** 2 * a_bessel**2 / RHO_TISSUE), 2e-3,
             "SAR = sigma w^2 |A_phi|^2 I_rms^2 / rho with A_phi = (mu0 a / 2) * integral of J1(ka) J1(kr) exp(-k h) dk, at the grid point nearest the loop radius")
rec.validate("Maxwell's A_phi of a circle in elliptic integrals (reference of the next check)", float(a_phi_maxwell(ts["r"][i_pt], ts["z"][0], a_f, Z_COIL)), a_bessel, 2e-3,
             "the same Bessel integral")
side_10g = (0.010 / RHO_TISSUE) ** (1.0 / 3.0)
gq, wq = np.polynomial.legendre.leggauss(16)
uq, wq3 = 0.5 * side_10g * gq, (0.5 * wq)[:, None, None] * (0.5 * wq)[None, :, None] * (0.5 * wq)[None, None, :]
best_cube = 0.0
for x0 in np.arange(0.0, 20.5, 1.0) * mm:                     # cube against the skin, centre at (x0, y0): scan one octant
    for y0 in np.arange(0.0, x0 + 0.5 * mm, 1.0 * mm):
        xx, yy, zz = np.meshgrid(x0 + uq, y0 + uq, 0.5 * side_10g + uq, indexing="ij")
        a2 = a_phi_maxwell(np.maximum(np.hypot(xx, yy), 1e-7), zz, a_f, Z_COIL) ** 2
        best_cube = max(best_cube, float(np.sum(wq3 * a2)))
rec.validate("largest 10 g cube average of the SAR under a filament loop (moving window on the rotated map)", ts["sar_10g"],
             SIG_MUSCLE * (2 * math.pi * F_REF) ** 2 * best_cube / RHO_TISSUE, 3e-2,
             f"direct Gauss integration of the same closed form over a cube of {side_10g * 1e3:.1f} mm (10 g at {RHO_TISSUE:.0f} kg/m3) against the skin, "
             "centre scanned in steps of 1 mm; the window of the study is a whole number of grid steps wide")

bem = es.AxiBEM(1.0)
bem.add_torus("w", 0.5, -1.2 * mm, RW, 64)
bem.add_disc("plane", 0.0, np.concatenate([np.linspace(0.44, 0.496, 60)[:-1], np.linspace(0.496, 0.504, 161), np.linspace(0.504, 0.56, 60)[1:]]))
c_chk = bem.capacitance()
rec.validate("capacitance of a wire over a plane, ring-charge boundary elements", -c_chk[0, 1] / (2 * math.pi * 0.5),
             2 * math.pi * es.EPS0 / math.acosh(1.2 / 0.5), 1e-2, "2 pi eps / acosh(h / a) per metre; ring of 0.5 m radius, wire 1.0 mm, 1.2 mm above the plane")


def leak_extrapolated(pitch, width, gap, d_body, n_pair, both=False, **kw):
    """Leak of the slotted screen on two meshes, extrapolated in the cell size (first-order error)."""
    n0, n1 = n_pair
    l0 = es.comb_leak(pitch, width, gap, d_body, n_x=n0, n_z=6 * n0, **kw)
    l1 = es.comb_leak(pitch, width, gap, d_body, n_x=n1, n_z=6 * n1, **kw)
    return l1["leak"] + (l1["leak"] - l0["leak"]) * n0 / (n1 - n0), ((l0, l1) if both else l1)


LEAK_MESH = (6, 9) if QUICK else (14, 22)
lk, _ = leak_extrapolated(0.3 * mm, 0.15 * mm, 1.0 * mm, 1.0 * mm, (20, 32), flat_source=True, n_y=2, half_span=0.2 * mm)
rec.validate("charge passing a grounded strip grating (finite elements, extrapolated)", lk, es.grating_leak(0.3 * mm, 0.15 * mm, 1.0 * mm, 1.0 * mm), 2e-2,
             "Maxwell's grating formula alpha = (p / 2 pi) ln(1 / sin(pi w / 2p)), flat electrode 1 mm in front, plane 1 mm behind; pitch 0.3 mm, strips 0.15 mm")
# the cell with a round wire (the one the study uses), in a geometry with a closed form: wire 1 mm from the grating, row of wires at 6 mm
CHK = dict(pitch=0.3 * mm, width=0.15 * mm, gap=1.0 * mm, d_body=abs(Z_COMB), wire_radius=RW, half_span=3 * mm)
lk_w, (cell0, cell1) = leak_extrapolated(CHK["pitch"], CHK["width"], CHK["gap"], CHK["d_body"], LEAK_MESH, both=True, wire_radius=RW, half_span=CHK["half_span"],
                                         depth=CHK["d_body"] + CHK["gap"] + 2 * RW + 3 * mm)
open_x = cell1["open"] + (cell1["open"] - cell0["open"]) * LEAK_MESH[0] / (LEAK_MESH[1] - LEAK_MESH[0])
rec.validate("capacitance of a round wire to the body in the finite-element cell of the screen, no fingers (extrapolated)", open_x,
             es.wire_array_capacitance(CHK["d_body"] + CHK["gap"] + RW, RW, 2 * CHK["half_span"]), 1e-2,
             "2 pi eps0 / (acosh(h / a) + ln(sinh(x) / x)), x = 2 pi sqrt(h^2 - a^2) / P: wire 1.0 mm, axis 2.12 mm from the body, mirror walls 3 mm away (row of wires at 6 mm)")
rec.validate("charge passing the strip grating from a round wire 1 mm behind it (finite elements, extrapolated)", lk_w,
             es.wire_grating_leak(CHK["pitch"], CHK["width"], CHK["gap"], CHK["d_body"], RW, 2 * CHK["half_span"]), 2e-2,
             "Maxwell's grating: the fraction alpha / (alpha + d) of the wire's charge passes, and the wire sees a plane moved back by alpha d / (alpha + d); "
             "pitch 0.3 mm, strips 0.15 mm, body 0.62 mm in front as in the study; the study's own gap of 0.08 mm has no closed form")
st = es.strip_array_eddy(0.2 * mm, None, SIG_CU * 18 * um, 1e3)
rec.validate("eddy loss of a thin strip in a normal field, resistance-limited limit", st["loss_per_m_per_H0sq"],
             (2 * math.pi * 1e3) ** 2 * MU0**2 * (0.2 * mm) ** 3 * SIG_CU * 18 * um / 24, 5e-3, "P' = w^2 B^2 width^3 sigma t / 24")
st = es.strip_array_eddy(2 * mm, None, 1e12, F_REF)
rec.validate("dipole moment of a perfectly conducting strip in a normal field", st["moment_per_m_per_H0"].real, -math.pi * (1 * mm) ** 2, 5e-3,
             "conformal-mapping solution K(x) = 2 H0 x / sqrt(a^2 - x^2): m' = -pi a^2 H0")
for wd, pt in ((0.10 * mm, 0.20 * mm), (COARSE_COMB["finger_m"], COARSE_COMB["pitch_m"])):
    st = es.strip_array_eddy(wd, pt, 1e12, F_REF)
    rec.validate(f"dipole moment of a strip in an array of perfectly conducting strips, width / pitch = {wd / pt:.1f} (periodic kernel)", st["moment_per_m_per_H0"].real,
                 es.grating_moment_perfect(wd, pt), 5e-3, "conformal-mapping solution for a grating in a normal field: m' = -(2 p^2 / pi) ln(1 / cos(pi w / 2p)) H0; "
                 f"an isolated strip would give {(-math.pi * (wd / 2) ** 2 / es.grating_moment_perfect(wd, pt) - 1) * 100:+.0f} %")
circ = na.circle(a_f, 0.0, 240)
rec.validate("polyline inductance of a circular loop", na.self_inductance(circ, RW), MU0 * a_f * (math.log(8 * a_f / RW) - 2), 5e-3,
             "mu0 a (ln(8a/rw) - 2), Neumann integral between the centre line and the surface filament")
rec.validate("polyline Biot-Savart on the axis of a loop", na.biot_savart(np.array([[0, 0, 10 * mm]]), circ)[0, 2],
             MU0 * a_f**2 / 2 / (a_f**2 + (10 * mm) ** 2) ** 1.5, 1e-3, "mu0 a^2 / 2 (a^2 + z^2)^1.5")

# ================================================================== 2. the coil in its real stack
log("assembling the stack")
CFG = dict(foil="thin", cube="plated", mur_ni=1.0, t_foil=T_FOIL)


def zs_foil(f):
    if CFG["foil"] == "thin":
        return rf.sheet_impedance_thin(f, SIG_CU, CFG["t_foil"])
    if CFG["foil"] == "thick":                       # surface impedance at the front face, half a foil above the sheet
        return rf.surface_impedance_layers(f, [(SIG_CU, 1.0, 1.0)]) - 1j * 2 * math.pi * f * MU0 * T_FOIL / 2
    return 1e9 + 0j


def zo_foil(f):
    return rf.sheet_odd_resistance(f, SIG_CU, CFG["t_foil"]) if CFG["foil"] == "thin" else 0.0


def zs_cube(f):
    if CFG["cube"] == "off":
        return 1e9 + 0j
    plating = [(s, CFG["mur_ni"] if s == SIG_NI else 1.0, t) for s, _, t in PLATING] if CFG["cube"] == "plated" else []
    return rf.surface_impedance_layers(f, plating + [(1.0 / RHO_NDFEB, 1.05, 1.0)])


def build(radii, wire="solid", litz=None, r_foil=R_EQ):
    parts = []
    for k, a in enumerate(radii):
        if wire == "solid":
            parts.append(rf.wire_cells(f"turn{k}", float(a), Z_COIL, RW, DELTA_MIN, k, **MESH))
        else:
            parts.append(rf.bundle_cells(f"turn{k}", float(a), Z_COIL, 0.5 * litz["d_bundle"], k))
    parts.append(rf.sheet_cells("foil", Z_FOIL_TOP - T_FOIL / 2, rf.graded_edges(min(26 * mm, r_foil), r_foil, SHEET_STEP), zs_foil, zo_foil))
    parts.append(rf.sheet_cells("magnet", Z_MAG, rf.graded_edges(26 * mm, R_EQ, 2 * SHEET_STEP), zs_cube))
    return rf.RingSystem(parts)


_CACHE = {}


def solve_cfg(system, f):
    key = (id(system), f, tuple(sorted(CFG.items())))
    if key not in _CACHE:
        _CACHE[key] = system.solve(f)
    return _CACHE[key]


def station(system, f, depth, tissue=TISSUE_UNIFORM, r_winding_extra=0.0, with_sar=False):
    """All electrical values of one coil at one station."""
    sol = solve_cfg(system, f)
    bz = rf.fields(system.r, system.z, sol["I"], np.array([1e-9]), np.array([depth]))[2][0]        # from every cell of the solution
    src = system.lumped_sources(sol["I"])                                                            # for the maps in tissue only
    tis = rf.tissue_loss_and_sar(src, f, tissue, **TIS_GRID)
    w = 2 * math.pi * f
    r_wire = sum(v for k, v in sol["R_parts"].items() if k.startswith("turn")) + r_winding_extra
    r_circ = w * sol["L"] / Q_CAP + R_LEAD
    r_tot = r_wire + sol["R_parts"]["foil"] + sol["R_parts"]["magnet"] + tis["R"] + r_circ
    out = dict(f_Hz=f, depth_m=depth, L_H=sol["L"], R_wire_ohm=r_wire, R_foil_ohm=sol["R_parts"]["foil"], R_magnet_ohm=sol["R_parts"]["magnet"],
               R_tissue_ohm=tis["R"], R_tank_estimate_ohm=r_circ, R_total_ohm=r_tot, Q=w * sol["L"] / r_tot, Q_without_tissue=w * sol["L"] / (r_tot - tis["R"]),
               b1_T_per_A=abs(bz), b1_phase_rad=float(np.angle(bz)), fom_T_per_A_rtohm=abs(bz) / math.sqrt(r_tot),
               sar_10g_W_per_kg_per_Arms2=tis["sar_10g"], sar_point_W_per_kg_per_Arms2=tis["sar_point"])
    return (out, sol, src, tis) if with_sar else out


solid = build(RADII)
log(f"stack assembled: {solid.n} rings")
rec.output("ring_count", solid.n)
rows, keep = [], {}
for f, d in zip(FREQS, DEPTHS):
    CFG.update(foil="thin", cube="plated")
    row, sol, src, tis = station(solid, f, d, with_sar=True)
    rows.append(row)
    if f == F_REF:
        keep = dict(sol=sol, src=src, tis=tis)
    log(f"  {f / 1e6:.3f} MHz: L {row['L_H'] * 1e9:.1f} nH, R {row['R_total_ohm'] * 1e3:.1f} mohm, Q {row['Q']:.1f}, B1 {row['b1_T_per_A'] * 1e6:.2f} uT/A")
rec.output("stations", rows)
# the lumped sources that the tissue maps use, against the sum over every cell of the solution
lump_b, all_b, lump_a, all_a = [], [], [], []
r_t = np.concatenate([np.linspace(0.5 * mm, 30 * mm, 60)] * 2)
z_t = np.concatenate([np.full(60, 0.25 * mm), np.full(60, 5 * mm)])
for f, d in zip(FREQS, DEPTHS):
    cur = solve_cfg(solid, f)["I"]
    lsrc = solid.lumped_sources(cur)
    lump_b.append(abs(rf.fields(*lsrc, np.array([1e-9]), np.array([d]))[2][0]))
    all_b.append(abs(rf.fields(solid.r, solid.z, cur, np.array([1e-9]), np.array([d]))[2][0]))
    if f == F_REF:
        lump_a, all_a = np.abs(rf.fields(*lsrc, r_t, z_t)[0]), np.abs(rf.fields(solid.r, solid.z, cur, r_t, z_t)[0])
worst = int(np.argmax(np.abs(np.array(lump_b) / np.array(all_b) - 1)))
rec.validate("field on the axis from the lumped sources of the solved coil (40 sectors per wire)", lump_b[worst], all_b[worst], 3e-3,
             "sum over every cell of the same solution, four depth stations (worst); the requirement lines use the sum over every cell")
worst = int(np.argmax(np.abs(lump_a / all_a - 1)))
rec.validate("vector potential in tissue from the lumped sources (the quantity behind tissue loss and SAR)", float(lump_a[worst]), float(all_a[worst]), 5e-3,
             "sum over every cell, 120 points 0.25 mm and 5 mm below the skin out to 30 mm radius (worst)")
rec.output("lumped_sources_field_on_axis_over_all_cells", [x / y for x, y in zip(lump_b, all_b)])

# why B1 differs from the filament model: filaments over a perfect image, filaments over the real foil, solved wires
fil5 = rf.RingSystem([rf.filament_cells("fil", RADII, Z_COIL),
                      rf.sheet_cells("foil", Z_FOIL_TOP - T_FOIL / 2, rf.graded_edges(26 * mm, R_EQ, SHEET_STEP), zs_foil, zo_foil)])
steps = []
for f, d, row in zip(FREQS, DEPTHS, rows):
    img_c = np.concatenate([np.ones(N_TURNS), -np.ones(N_TURNS)]).astype(complex)
    b_img = abs(rf.fields(np.concatenate([RADII, RADII]), np.concatenate([np.full(N_TURNS, Z_COIL), np.full(N_TURNS, 2 * Z_FOIL_TOP - Z_COIL)]), img_c,
                          np.array([1e-9]), np.array([d]))[2][0])
    sfil = fil5.solve(f)
    b_fil = abs(fil5.b_field(sfil["I"], np.array([1e-9]), np.array([d]))[1][0])
    steps.append(dict(depth_m=d, filaments_over_perfect_image_T_per_A=b_img, filaments_over_real_foil_T_per_A=b_fil, solved_wires_over_real_foil_T_per_A=row["b1_T_per_A"]))
rec.output("b1_model_steps", steps)
cen = []
for k in range(N_TURNS):
    sl = solid.slices[f"turn{k}"]
    cur = keep["sol"]["I"][sl]
    cen.append(dict(turn=k, dr_m=float((np.sum(cur * solid.r[sl]) / np.sum(cur)).real - RADII[k]), dz_m=float((np.sum(cur * solid.z[sl]) / np.sum(cur)).real - Z_COIL)))
rec.output("current_centroid_shift_at_10mm_station", cen)
# sheet currents per ampere of coil current, for the Lorentz forces of S05
sl_f, sl_m = solid.slices["foil"], solid.slices["magnet"]
rec.output("sheet_currents_at_10mm_station", dict(
    foil_radius_m=solid.r[sl_f], foil_A_per_m_per_A=np.abs(keep["sol"]["I"][sl_f]) / solid.du[sl_f],
    magnet_radius_m=solid.r[sl_m], magnet_face_A_per_m_per_A=np.abs(keep["sol"]["I"][sl_m]) / solid.du[sl_m],
    note="magnitude of the azimuthal sheet current in the 35 um foil and in the plated magnet face behind it"))

# first-order estimate of the panels for comparison: Bessel skin term plus proximity from the field at the wire centres
first_order = []
for f in FREQS:
    r_skin = sum(2 * math.pi * a * rf.wire_z_per_m(D_WIRE, f).real for a in RADII)
    r_prox = 0.0
    for i, a in enumerate(RADII):
        oth = [j for j in range(N_TURNS) if j != i]
        rs = np.concatenate([RADII[oth], RADII])
        zs = np.concatenate([np.full(len(oth), Z_COIL), np.full(N_TURNS, 2 * Z_FOIL_TOP - Z_COIL)])
        cs = np.concatenate([np.ones(len(oth)), -np.ones(N_TURNS)])
        _, br, bz = rf.fields(rs, zs, cs.astype(complex), np.array([a]), np.array([Z_COIL]))
        r_prox += 2 * math.pi * a * 4 * math.pi * rf.RHO_CU * rf.wire_prox_factor(D_WIRE, f) * (abs(br[0]) ** 2 + abs(bz[0]) ** 2) / MU0**2
    first_order.append(dict(f_Hz=f, R_skin_ohm=r_skin, R_proximity_ohm=r_prox, R_wire_ohm=r_skin + r_prox))
rec.output("wire_loss_first_order_model", first_order)
rec.output("wire_loss_solved_over_first_order", [r["R_wire_ohm"] / fo["R_wire_ohm"] for r, fo in zip(rows, first_order)])
rec.output("comparison_with_basis", dict(
    L_over_basis=rows[1]["L_H"] / b["coil_inductance_H"],
    R_total_over_basis=[r["R_total_ohm"] / x for r, x in zip(rows, b["coil_resistance_total_ohm"])],
    Q_over_basis=[r["Q"] / x for r, x in zip(rows, b["coil_q_model"])],
    b1_over_basis_min=[r["b1_T_per_A"] / x for r, x in zip(rows, B1_MIN)]))

rec.require("REQ-RFC-001", "coil inductance in the real stack (10 mm station)", rows[1]["L_H"], "H",
            (0.9 * b["coil_inductance_H"], 1.1 * b["coil_inductance_H"]), "within", "tolerance +-10 % of coil_inductance_H")
rec.require("REQ-RFC-002", "skin to wire centre used in the model (an input, not a result)", -Z_COIL, "m", b["coil_wire_centre_to_skin_m"], "info",
            "the model takes the value of the basis, so this line cannot fail and is not judged")
rec.require("REQ-RFC-002", "room between the top of the wire and the inner face of the cover, where the screen of REQ-RFC-016 has to go",
            round(-Z_COIL - RW - COVER, 9) + 0.0, "m", None, "info",
            "zero: wire top and cover both end 0.7 mm behind the skin, so REQ-RFC-002 and REQ-RFC-016 conflict; the model puts the screen copper inside the cover")
for row, lim, d in zip(rows, B1_MIN, DEPTHS):
    rec.require("REQ-RFC-004", f"B1 perpendicular to B0 per ampere on the axis at {d * 1e3:.0f} mm", row["b1_T_per_A"], "T/A", lim, ">=",
                "solid wire with solved current distribution over the real foil and plated magnet")
rec.require("REQ-RFC-005", "lowest coil Q of the four stations (tissue, foil, magnet, tank estimate included)", min(r["Q"] for r in rows), "-",
            b["coil_q_min"], ">=", "tank estimate: capacitor Q 2000 and 10 mohm of joints (E)")

r_off = np.array([5 * mm, 10 * mm, 15 * mm])
_, br_o, bz_o = rf.fields(solid.r, solid.z, keep["sol"]["I"], r_off, np.full(3, DEPTHS[1]))
rec.output("b1_perp_off_axis_at_10mm_depth", dict(radius_m=r_off, across_b0_T_per_A=np.hypot(np.abs(br_o), np.abs(bz_o)), along_b0_T_per_A=np.abs(bz_o),
                                                  note="B0 taken along x everywhere; across B0 both field components count, along B0 only the axial one"))

# ---- shield variants: foil against thick copper, no foil, bare magnet, plating sensitivity
log("shield variants")
variants = {}


def variant(name, **cfg):
    if QUICK and name not in ("thick copper", "no foil, plated magnet only", "foil 70 um"):
        return                                           # a quick run keeps the three cases that later lines use
    CFG.update(foil="thin", cube="plated", mur_ni=1.0, t_foil=T_FOIL)
    CFG.update(cfg)
    every = not QUICK and name in ("thick copper", "no foil, plated magnet only")      # the others, and a quick run, at the 10 mm station only
    variants[name] = [station(solid, f, d) for f, d in (zip(FREQS, DEPTHS) if every else [(F_REF, DEPTHS[1])])]


variant("thick copper", foil="thick")
variant("no foil, plated magnet only", foil="off")
variant("no foil, bare NdFeB", foil="off", cube="bare")
variant("no conductor behind the coil", foil="off", cube="off")
variant("foil 18 um", t_foil=18 * um)
variant("foil 70 um", t_foil=70 * um)
variant("foil 35 um, nickel permeability 10", mur_ni=10.0)
variant("foil 35 um, no magnet", cube="off")
CFG.update(foil="thin", cube="plated", mur_ni=1.0, t_foil=T_FOIL)
rec.output("shield_variants", variants)
by_depth = {r["depth_m"]: r for r in rows}
snr_vs_thick = [by_depth[t["depth_m"]]["fom_T_per_A_rtohm"] / t["fom_T_per_A_rtohm"] for t in variants["thick copper"]]
snr_nofoil = [r["fom_T_per_A_rtohm"] / t["fom_T_per_A_rtohm"] for r, t in zip(variants["no foil, plated magnet only"], variants["thick copper"])]
rec.output("snr_35um_foil_over_thick_copper", snr_vs_thick)
rec.output("snr_no_foil_over_thick_copper", snr_nofoil)
# Without the foil the image current has to cross the insulated joints of the cubes.  It cannot: it runs down one cube
# wall and up the next (2 x 12.7 mm of plating per joint).  A circular path crosses 4 / (pi pitch) joints per metre.
joint_factor = 1.0 + 4.0 / (math.pi * b["plate_pitch_m"]) * 2 * b["plate_cube_edge_m"]
nofoil_joint = []
for r, t in zip(variants["no foil, plated magnet only"], variants["thick copper"]):
    r_tot = r["R_total_ohm"] + (joint_factor - 1.0) * r["R_magnet_ohm"]
    nofoil_joint.append(r["b1_T_per_A"] / math.sqrt(r_tot) / t["fom_T_per_A_rtohm"])
rec.output("snr_no_foil_over_thick_copper_with_insulated_joints_estimate", dict(path_length_factor=joint_factor, snr=nofoil_joint,
           note="engineering estimate: loss in the plating multiplied by the longer current path; the axisymmetric model itself has no joints"))
# what the solved coil means for the planning values of the basis: SNR ~ B1 / sqrt(R), dead time = fixed part + 20 time constants
snr_vs_basis = [(st["solved_wires_over_real_foil_T_per_A"] / st["filaments_over_perfect_image_T_per_A"]) * math.sqrt(rb / r["R_total_ohm"])
                for st, r, rb in zip(steps, rows, b["coil_resistance_total_ohm"])]
dead = [b["rf_dead_time_fixed_s"] + b["rf_ringdown_time_constants_count"] * 2 * r["L_H"] / r["R_total_ohm"] for r in rows]
rec.output("consequences_for_planning_values", dict(
    snr_factor_at_equal_timing=snr_vs_basis, dead_time_passive_s=dead, dead_time_basis_s=b["rf_dead_time_passive_s"],
    peak_power_factor_for_the_same_b1=[(st["filaments_over_perfect_image_T_per_A"] / st["solved_wires_over_real_foil_T_per_A"]) ** 2 * r["R_total_ohm"] / rb
                                       for st, r, rb in zip(steps, rows, b["coil_resistance_total_ohm"])],
    note="B1 / sqrt(R) of this study over the filament model of the basis; the higher resistance also shortens the ring-down, which S02 and S04 must fold in"))
rec.require("REQ-RFC-003", "SNR (B1 / sqrt R) with the 35 um foil relative to thick copper, lowest of four stations", min(snr_vs_thick), "-", None, "info",
            f"basis quotes 0.984 to 0.997 (VI v01, at the higher frequencies of the 6-along plate); without foil: {min(nofoil_joint):.2f} to {max(nofoil_joint):.2f} "
            "once the insulated joints of the cubes are counted (estimate)")
rec.require("REQ-RFC-003", "share of the coil resistance that is loss in the 35 um foil, largest of four stations",
            max(r["R_foil_ohm"] / r["R_total_ohm"] for r in rows), "-", None, "info", "loss in the plated magnet behind the foil: "
            f"{max(r['R_magnet_ohm'] for r in rows) * 1e6:.1f} uohm at most")

# the size of the foil, which the basis does not give: two smaller discs against the foil of the plate's size
foil_size = {}
if not QUICK:
    for name, r_foil in R_FOIL_SMALL.items():
        small = build(RADII, r_foil=r_foil)
        srows = [station(small, f, d) for f, d in zip(FREQS, DEPTHS)]
        foil_size[name] = dict(foil_radius_m=r_foil, b1_T_per_A=[r["b1_T_per_A"] for r in srows], R_total_ohm=[r["R_total_ohm"] for r in srows],
                               R_magnet_ohm=[r["R_magnet_ohm"] for r in srows], L_H=[r["L_H"] for r in srows], Q=[r["Q"] for r in srows],
                               b1_over_full_foil=[r["b1_T_per_A"] / r0["b1_T_per_A"] for r, r0 in zip(srows, rows)],
                               R_total_over_full_foil=[r["R_total_ohm"] / r0["R_total_ohm"] for r, r0 in zip(srows, rows)],
                               snr_over_full_foil=[r["fom_T_per_A_rtohm"] / r0["fom_T_per_A_rtohm"] for r, r0 in zip(srows, rows)],
                               b1_over_basis_min=[r["b1_T_per_A"] / x for r, x in zip(srows, B1_MIN)])
        log(f"  foil radius {r_foil * 1e3:.1f} mm: B1 x {foil_size[name]['b1_over_full_foil'][1]:.4f}, R x {foil_size[name]['R_total_over_full_foil'][1]:.4f} at 10 mm")
        del small
    rec.output("foil_size_variants", dict(full_foil_radius_m=R_EQ, variants=foil_size,
               note="beyond the smaller foil the RF field reaches the plated magnet face, which the model takes as a continuous sheet without the joints between the cubes"))
    small22 = foil_size["just_beyond_the_winding"]
    rec.require("REQ-RFC-004", "B1 per ampere over the minimum with the foil cut back to 22 mm radius (a design option, not the basis), lowest of four stations",
                min(small22["b1_over_basis_min"]), "-", None, "info",
                f"B1 x {min(small22['b1_over_full_foil']):.3f} to {max(small22['b1_over_full_foil']):.3f}, resistance x {min(small22['R_total_over_full_foil']):.3f} to "
                f"{max(small22['R_total_over_full_foil']):.3f} against the foil of the plate's size; the uncovered magnet face then carries RF current across the cube joints")

# field behind the foil (for the coupling to the gradient board)
CFG.update(foil="thin", cube="off")
s_on = solve_cfg(solid, F_REF)
CFG.update(foil="off", cube="off")
s_off = solve_cfg(solid, F_REF)
CFG.update(foil="thin", cube="plated")
r_b = np.linspace(2 * mm, 30 * mm, 29)
bz_on = rf.fields(solid.r, solid.z, s_on["I"], r_b, np.full(len(r_b), Z_BOARD))[2]
bz_off = rf.fields(solid.r, solid.z, s_off["I"], r_b, np.full(len(r_b), Z_BOARD))[2]
shield_factor = float(np.sqrt(np.mean(np.abs(bz_on) ** 2) / np.mean(np.abs(bz_off) ** 2)))
rec.output("rf_field_at_gradient_board_with_foil_over_without", shield_factor)
dL_dh = None
if not QUICK:
    # sensitivity of the inductance to the distance between coil and foil (used by S05 for microphonics)
    dh = 0.1 * mm
    parts = [rf.wire_cells(f"turn{k}", float(a), Z_COIL, RW, DELTA_MIN, k, **dict(MESH, h0=0.4, aspect=1.8)) for k, a in enumerate(RADII)]
    ll = []
    for shift in (-dh, dh):
        sys_s = rf.RingSystem(parts + [rf.sheet_cells("foil", Z_FOIL_TOP - T_FOIL / 2 + shift, rf.graded_edges(26 * mm, R_EQ, 2 * SHEET_STEP), zs_foil, zo_foil)])
        ll.append(sys_s.solve(F_REF)["L"])
    dL_dh = (ll[0] - ll[1]) / (2 * dh)               # dL / d(spacing): the spacing grows when the foil moves back
    rec.output("dL_per_coil_to_foil_distance_H_per_m", dL_dh)
    rec.output("relative_inductance_change_per_um_of_spacing", dL_dh * 1e-6 / rows[1]["L_H"])

# ================================================================== 3. tissue and safety
log("tissue, SAR, capacitance")
lay = [station(solid, f, d, tissue=TISSUE_LAYERED) for f, d in zip(FREQS, DEPTHS)]
p_avg = b["rf_average_power_limit_W"]
sar_uniform = [p_avg / r["R_total_ohm"] * r["sar_10g_W_per_kg_per_Arms2"] for r in rows]
sar_layered = [p_avg / r["R_total_ohm"] * r["sar_10g_W_per_kg_per_Arms2"] for r in lay]
rec.output("tissue", dict(
    uniform_muscle=dict(R_tissue_ohm=[r["R_tissue_ohm"] for r in rows], sar_10g_at_limit_W_per_kg=sar_uniform,
                        sar_point_at_limit_W_per_kg=[p_avg / r["R_total_ohm"] * r["sar_point_W_per_kg_per_Arms2"] for r in rows]),
    skin_fat_muscle=dict(R_tissue_ohm=[r["R_tissue_ohm"] for r in lay], sar_10g_at_limit_W_per_kg=sar_layered,
                         sar_point_at_limit_W_per_kg=[p_avg / r["R_total_ohm"] * r["sar_point_W_per_kg_per_Arms2"] for r in lay]),
    average_power_W=p_avg, note="all of the average power is taken as coil current: I_rms^2 = P / R_total"))
rec.require("REQ-SEQ-009", "local 10 g SAR at the 1.0 W average power limit, uniform muscle from the skin, worst station", max(sar_uniform), "W/kg",
            b["perf_sar_10g_max_W_per_kg"], "<=", f"induced (inductive) field only; skin / fat / muscle layers give {max(sar_layered):.3f} W/kg; "
            "the capacitive current adds to this unless the screen is fitted (REQ-SAF-005)")

# ---- capacitance of the turns to body, shield and screen (boundary elements, uniform dielectric)
N_TH = 40 if QUICK else 64
R_PL = 45 * mm


def cap_model(screen: bool):
    m = es.AxiBEM(EPS_COVER)
    for k, a in enumerate(RADII):
        m.add_torus(f"turn{k}", float(a), Z_COIL, RW, N_TH)
    fine = 0.06 * mm if not QUICK else 0.12 * mm
    m.add_disc("body", 0.0, rf.graded_edges(21 * mm, R_PL, 0.15 * mm if not QUICK else 0.3 * mm, 1.15))
    m.add_disc("foil", Z_FOIL_TOP, rf.graded_edges(24 * mm, R_PL, 0.5 * mm, 1.2))
    if screen:
        e1 = np.arange(0.0, 7.5 * mm, 0.5 * mm)
        e2 = np.arange(7.5 * mm, 19.5 * mm, fine)
        m.add_disc("screen", Z_COMB, np.concatenate([e1, e2, rf.graded_edges(0.0, 2.5 * mm, 0.2 * mm, 1.3)[1:] + 19.5 * mm]))
    return m, m.capacitance()


bem0, c0 = cap_model(False)
i_body, i_foil = bem0.names.index("body"), bem0.names.index("foil")
c_tb = -c0[:N_TURNS, i_body]                         # turn to body, F
c_tf = -c0[:N_TURNS, i_foil]
x_se = (np.arange(N_TURNS) + 0.5) / N_TURNS          # turn potential / tank voltage, inner end at ground
feeds = {"single-ended, outer end hot": x_se, "single-ended, inner end hot": 1 - x_se, "balanced about the middle turn": x_se - 0.5,
         "balanced, 2 % imbalance": x_se - 0.5 + 0.02}
x_null = x_se - float(np.sum(c_tb * x_se) / np.sum(c_tb))


def body_current(c_turn, x, scale=1.0):
    """rms current into a grounded body during a pulse at each station [A]."""
    return [abs(float(np.sum(c_turn * x))) * 2 * math.pi * f * v / math.sqrt(2) * scale for f, v in zip(FREQS, V_TANK)]


cap = dict(turn_to_body_F=c_tb, turn_to_foil_F=c_tf, coil_to_body_total_F=float(c_tb.sum()), coil_to_foil_total_F=float(c_tf.sum()),
           permittivity_used=EPS_COVER, upper_bound_factor_for_former_permittivity=EPS_FORMER / EPS_COVER,
           no_screen_body_current_rms_during_pulse_A={k: body_current(c_tb, x) for k, x in feeds.items()},
           tap_position_that_nulls_the_body_current=float(np.sum(c_tb * x_se) / np.sum(c_tb)))
log(f"  coil to body {cap['coil_to_body_total_F'] * 1e12:.1f} pF; single-ended current {max(cap['no_screen_body_current_rms_during_pulse_A']['single-ended, outer end hot']) * 1e3:.0f} mA rms")

# ---- the slotted screen: leak, eddy loss, effect on B1
r_c = np.linspace(0.25 * mm, 21 * mm, 250)
_, br_c, bz_c = rf.fields(solid.r, solid.z, keep["sol"]["I"], r_c, np.full(len(r_c), Z_COMB))
hn2, ht2 = np.abs(bz_c / MU0) ** 2, np.abs(br_c / MU0) ** 2
ring = 2 * math.pi * r_c * (r_c[1] - r_c[0])
r_tot_ref = rows[1]["R_total_ohm"]
gap_c, d_body_c = abs(Z_COMB - (Z_COIL + RW)), abs(Z_COMB)
combs = [("coarse comb: 35 um copper, pitch 2.0 mm, fingers 1.8 mm (width assumed)", COARSE_COMB["pitch_m"], COARSE_COMB["finger_m"], COARSE_COMB["copper_m"]),
         ("35 um copper, pitch 0.30 mm, fingers 0.15 mm", 0.30 * mm, 0.15 * mm, 35 * um),
         ("18 um copper, pitch 0.30 mm, fingers 0.15 mm", 0.30 * mm, 0.15 * mm, 18 * um),
         ("18 um copper, pitch 0.20 mm, fingers 0.10 mm", 0.20 * mm, 0.10 * mm, 18 * um),
         ("9 um copper, pitch 0.20 mm, fingers 0.10 mm", 0.20 * mm, 0.10 * mm, 9 * um),
         ("9 um copper, pitch 0.20 mm, fingers 0.14 mm", 0.20 * mm, 0.14 * mm, 9 * um)]
if QUICK:
    combs = combs[:1] + combs[3:4]
comb_rows = []
for name, pitch, width, t_cu in combs:
    row = dict(design=name, pitch_m=pitch, finger_m=width, copper_m=t_cu)
    per_f = []
    for f, st_row in zip(FREQS, rows):
        e = es.strip_array_eddy(width, pitch, SIG_CU * t_cu, f)
        r_normal = 2 * e["loss_per_m_per_H0sq"] * float(np.sum(hn2 * ring)) / pitch            # fingers radial: 2 pi r / pitch of them
        r_tang = 4 * rf.sheet_odd_resistance(f, SIG_CU, t_cu) * float(np.sum(ht2 * ring)) * width / pitch
        per_f.append(dict(R_normal_field_ohm=r_normal, R_tangential_field_ohm=r_tang, q_loss_fraction=(r_normal + r_tang) / (st_row["R_total_ohm"] + r_normal + r_tang)))
    row["per_station"] = per_f
    row["q_loss_fraction_max"] = max(p["q_loss_fraction"] for p in per_f)
    # change of B1 at 10 mm by the dipole moments of the fingers (equivalent ring currents K = -d(m' H_n / pitch)/dr)
    e = es.strip_array_eddy(width, pitch, SIG_CU * t_cu, F_REF)
    ms = e["moment_per_m_per_H0"] * (bz_c / MU0) / pitch
    k_eq = -np.gradient(ms, r_c) * (r_c[1] - r_c[0])
    db = rf.fields(r_c, np.full(len(r_c), Z_COMB), k_eq, np.array([1e-9]), np.array([DEPTHS[1]]))[2][0]
    row["b1_change_at_10mm_fraction"] = float((db / rows[1]["b1_T_per_A"]).real)
    lk, cell = leak_extrapolated(pitch, width, gap_c, d_body_c, LEAK_MESH, wire_radius=RW, half_span=0.5 * float(RADII[1] - RADII[0]))
    row["charge_leak_fraction"] = float(lk)
    row["body_current_rms_A"] = {k: body_current(c_tb, x, lk) for k, x in feeds.items()}
    row["body_current_single_ended_max_A"] = max(row["body_current_rms_A"]["single-ended, outer end hot"])
    comb_rows.append(row)
    log(f"  screen '{name}': Q loss {row['q_loss_fraction_max'] * 100:.1f} %, leak {lk * 100:.1f} %, single-ended {row['body_current_single_ended_max_A'] * 1e3:.1f} mA")
rec.output("screen_designs", comb_rows)
bem1, c1 = cap_model(True)
i_scr = bem1.names.index("screen")
c_ts = -c1[:N_TURNS, i_scr]
c_tb_solid = -c1[:N_TURNS, bem1.names.index("body")]
cap.update(turn_to_solid_screen_F=c_ts, coil_to_solid_screen_total_F=float(c_ts.sum()),
           tank_capacitance_added_by_screen_F=float(np.sum(c_ts * x_se**2)),
           tuning_shift_fraction_by_screen=[-0.5 * float(np.sum(c_ts * x_se**2)) / c for c in b["rf_tank_c_parallel_F"]],
           coil_to_body_behind_solid_screen_F=float(c_tb_solid.sum()),
           peak_field_in_screen_insulation_V_per_m=max(V_TANK) / gap_c)
rec.output("capacitance", cap)
ok = [r for r in comb_rows if r["q_loss_fraction_max"] <= 0.05 and r["body_current_single_ended_max_A"] <= b["safe_body_rf_current_max_A"]]
chosen = min(ok, key=lambda r: (round(r["body_current_single_ended_max_A"], 4), r["q_loss_fraction_max"])) if ok else min(comb_rows, key=lambda r: r["q_loss_fraction_max"])
memo = comb_rows[0]
rec.output("screen_chosen", chosen["design"])
rec.require("REQ-RFC-016", "coil Q lost to a comb at the coarse end of the system memo's wording (35 um copper, pitch 2.0 mm, fingers 1.8 mm assumed)",
            memo["q_loss_fraction_max"], "-", 0.05, "<=",
            "limit 5 % from the text of REQ-RFC-016 (no key in design_basis.yaml); the memo says only 'slots at <= 2 mm pitch', the finger width is assumed; "
            "order of magnitude only: the long-strip model is outside its range (the normal field changes sign every 2.25 mm along a finger 1.8 mm wide)")
rec.require("REQ-RFC-016", f"coil Q lost to the screen proposed here ({chosen['design']})", chosen["q_loss_fraction_max"], "-", 0.05, "<=",
            f"charge leak {chosen['charge_leak_fraction'] * 100:.1f} %, B1 change at 10 mm {chosen['b1_change_at_10mm_fraction'] * 100:+.2f} %; fingers only: "
            "the ground bus and the copper where radial fingers branch are not in the model")
i_none = max(cap["no_screen_body_current_rms_during_pulse_A"]["single-ended, outer end hot"])
i_bal = max(cap["no_screen_body_current_rms_during_pulse_A"]["balanced about the middle turn"])
rec.require("REQ-SAF-005", "RF current through a grounded body during a pulse, no screen, single-ended feed, worst station", i_none, "A",
            b["safe_body_rf_current_max_A"], "info", "the case the requirement exists to prevent; not a design state")
rec.require("REQ-SAF-005", "the same with a feed balanced about the middle turn and no screen", i_bal, "A", b["safe_body_rf_current_max_A"], "info",
            "a spiral is not symmetric: the outer turns couple more, so a symmetric feed leaves this residue; under the limit but without margin: "
            f"{max(cap['no_screen_body_current_rms_during_pulse_A']['balanced, 2 % imbalance']) * 1e3:.1f} mA with 2 % imbalance of the feed")
rec.require("REQ-SAF-005", f"RF current through a grounded body during a pulse with the screen proposed here, single-ended feed ({chosen['design']})",
            chosen["body_current_single_ended_max_A"], "A", b["safe_body_rf_current_max_A"], "<=", "worst station; a balanced feed lowers it further")

# ================================================================== 4. what is not axisymmetric
log("spiral, lead-out, gradient board")
pitch_t = float(RADII[1] - RADII[0])
img = Z_FOIL_TOP
conc = [na.circle(float(a), Z_COIL, 360) for a in RADII]
pts_axis = np.array([[0.0, 0.0, d] for d in DEPTHS])


def with_image(path, pts):
    return na.biot_savart(pts, path) - na.biot_savart(pts, na.mirror(path, img))


b_conc = sum(with_image(c, pts_axis) for c in conc)
l_conc = sum(na.neumann(ci, cj + np.array([0.0, 0.0, RW])) - na.neumann(ci, na.mirror(cj, img)) for ci in conc for cj in conc)
spirals = {"centre line 7.875 to 19.125 mm (turn centres as in the model)": (RADII[0] - pitch_t / 2, RADII[-1] + pitch_t / 2),
           "centre line 9 to 18 mm (as dimensioned)": (RADII[0], RADII[-1])}
nonaxi = {}
for name, (r0, r1) in spirals.items():
    sp_only = na.spiral(r0, r1, N_TURNS, Z_COIL)
    sp_lead = na.spiral_with_lead(r0, r1, N_TURNS, Z_COIL, drop=1.1 * mm, r_exit=22 * mm)
    b_s, b_l = with_image(sp_only, pts_axis), with_image(sp_lead, pts_axis)
    nonaxi[name] = dict(
        b1z_over_concentric=(b_s[:, 2] / b_conc[:, 2]), b1z_with_lead_over_concentric=(b_l[:, 2] / b_conc[:, 2]),
        transverse_over_axial_with_lead=(np.hypot(b_l[:, 0], b_l[:, 1]) / np.abs(b_l[:, 2])),
        b1_along_b0_over_axial_with_lead=(b_l[:, 0] / b_l[:, 2]),
        inductance_over_concentric=na.self_inductance(sp_only, RW, img) / l_conc,
        inductance_with_lead_over_concentric=na.self_inductance(sp_lead, RW, img) / l_conc)
rec.output("spiral_and_lead_out", nonaxi)
# coupling to the gradient board: mutual inductance against a lateral offset of the coil (free space), then shielded by the foil
gpaths = {"Gx": gb.gx_paths(Z_BOARD), "Gy": gb.gy_paths(Z_BOARD)}
coup = {}
for gname, paths in gpaths.items():
    gpoly = [na.resample(p, 1.0 * mm) for p in paths]
    for off_name, (ox, oy) in {"centred": (0.0, 0.0), "coil 1 mm off along x": (1 * mm, 0.0), "coil 1 mm off along y": (0.0, 1 * mm),
                               "coil 1 mm off along both": (1 * mm, 1 * mm)}.items():
        m_tot = 0.0
        for a in RADII:
            c = na.circle(float(a), Z_COIL, 120, ox, oy)
            m_tot += sum(na.neumann(c, g) for g in gpoly)
        coup[f"{gname}, {off_name}"] = m_tot
m_worst = max(abs(v) for v in coup.values())
rec.output("gradient_board_coupling", dict(
    mutual_inductance_free_space_H=coup, worst_H=m_worst, rf_shielding_by_foil=shield_factor,
    rf_voltage_induced_in_gradient_coil_at_45A_V=2 * math.pi * F_REF * m_worst * shield_factor * max(b["rf_coil_peak_current_model_A"]),
    detuning_fraction_if_gradient_coil_shorted=0.5 * (m_worst * shield_factor) ** 2 / (rows[1]["L_H"] * 8e-6),
    voltage_in_rf_coil_from_gradient_edge_V=m_worst * b["grad_current_operating_max_A"] / b["grad_rise_time_max_s"],
    note="gradient coil inductance 8 uH (imaging/s04 estimate) used for the detuning; the low-frequency pulse from a gradient edge is far below the pass band"))

# ================================================================== 5. Litz upgrade rule
log("Litz coil")
litz_radii = np.array([LITZ["r_out"] - i * LITZ["pitch"] for i in range(LITZ["turns"])])
lz = build(litz_radii, wire="litz", litz=LITZ)
a_b = 0.5 * LITZ["d_bundle"]
litz_rows = []
for f, d, srow in zip(FREQS, DEPTHS, rows):
    sol = lz.solve(f)
    cur = sol["I"]
    g_strand = 4 * math.pi * rf.RHO_CU * rf.wire_prox_factor(LITZ["d_strand"], f)        # R' per strand = g |H / I|^2
    r_dc = LITZ["lay"] * rf.wire_z_per_m(LITZ["d_strand"], f).real / LITZ["strands"]       # per metre of bundle, strand skin effect included
    r_strand_dc = r_prox = 0.0
    for k, a in enumerate(litz_radii):
        sl = lz.slices[f"turn{k}"]
        other = np.ones(lz.n, bool)
        other[sl] = False
        _, br, bz = rf.fields(lz.r[other], lz.z[other], cur[other], lz.r[sl], lz.z[sl])
        # own bundle: uniform current density, H = I rho / (2 pi a^2) around the bundle axis
        dr, dz = lz.r[sl] - a, lz.z[sl] - Z_COIL
        hr, hz = br / MU0 + dz / (2 * math.pi * a_b**2), bz / MU0 - dr / (2 * math.pi * a_b**2)
        h2 = float(np.sum(lz.share[sl] * (np.abs(hr) ** 2 + np.abs(hz) ** 2)))
        r_strand_dc += 2 * math.pi * a * r_dc
        r_prox += 2 * math.pi * a * LITZ["strands"] * g_strand * h2
    src = (lz.r, lz.z, cur)
    bz_ax = abs(rf.fields(*src, np.array([1e-9]), np.array([d]))[2][0])
    tis = rf.tissue_loss_and_sar(src, f, TISSUE_UNIFORM, n_r=90 if QUICK else 150, n_z=80 if QUICK else 130, cube_step=1.0 * mm)
    w = 2 * math.pi * f
    row = dict(f_Hz=f, L_H=sol["L"], b1_T_per_A=bz_ax, R_strands_dc_ohm=r_strand_dc, R_strands_proximity_ohm=r_prox, R_foil_ohm=sol["R_parts"]["foil"],
               R_magnet_ohm=sol["R_parts"]["magnet"], R_tissue_ohm=tis["R"], R_tank_estimate_ohm=w * sol["L"] / Q_CAP + R_LEAD)
    for label, fac in (("ideal", 1.0), ("strand_loss_x2", 2.0), ("strand_loss_x2p5", 2.5)):
        r_tot = fac * (r_strand_dc + r_prox) + row["R_foil_ohm"] + row["R_magnet_ohm"] + row["R_tissue_ohm"] + row["R_tank_estimate_ohm"]
        row[f"R_total_{label}_ohm"] = r_tot
        row[f"Q_{label}"] = w * sol["L"] / r_tot
        row[f"gain_over_solid_{label}"] = bz_ax / math.sqrt(r_tot) / srow["fom_T_per_A_rtohm"]
        row[f"ring_down_time_constant_over_solid_{label}"] = (sol["L"] / r_tot) / (srow["L_H"] / srow["R_total_ohm"])
    litz_rows.append(row)
rec.output("litz_10_turn", litz_rows)
l10 = litz_rows[1]
log(f"  Litz at 10 mm: ideal {l10['gain_over_solid_ideal']:.3f}, x2 {l10['gain_over_solid_strand_loss_x2']:.3f}, x2.5 {l10['gain_over_solid_strand_loss_x2p5']:.3f}")
rec.require("REQ-RFC-017", "predicted B1 / sqrt(R) at 10 mm of the 10-turn Litz coil over the solid coil, ideal strands", l10["gain_over_solid_ideal"], "-", 1.15, "info",
            "REQ-RFC-017 is a rule for a measurement, not a value the design must reach; limit 1.15 and goal 1.4 from its text")
rec.require("REQ-RFC-017", "the same with strand loss 2 x ideal", l10["gain_over_solid_strand_loss_x2"], "-", 1.15, "info", "strand-loss factor range of the basis (VI-010)")
rec.require("REQ-RFC-017", "the same with strand loss 2.5 x ideal", l10["gain_over_solid_strand_loss_x2p5"], "-", 1.15, "info",
            f"ring-down time constant {l10['ring_down_time_constant_over_solid_strand_loss_x2']:.2f} x the solid coil at 2 x")

# ================================================================== figures
log("figures")
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
sol = keep["sol"]
ax = axs[0]
for k in range(N_TURNS):
    sl = solid.slices[f"turn{k}"]
    jj = np.abs(sol["I"][sl]) / (solid.du[sl] * solid.dv[sl])
    sc = ax.scatter(solid.r[sl] / mm, solid.z[sl] / mm, c=jj / 1e6, s=3, cmap="viridis", vmin=0, vmax=np.percentile(jj, 99.5) / 1e6)
ax.axhline(0, color="k", lw=0.8)
ax.axhline(Z_COMB / mm, color="tab:red", lw=0.8, ls="--")
ax.set(xlabel="radius (mm)", ylabel="z (mm); skin at 0", title=f"current density in the five turns at {F_REF / 1e6:.2f} MHz, 1 A", xlim=(8, 19), ylim=(-2.0, 0.2))
ax.set_aspect("equal")
fig.colorbar(sc, ax=ax, label="|J| (A/mm2 per A)", shrink=0.6)
ax = axs[1]
labels = [f"{d * 1e3:.0f} mm\n{f / 1e6:.2f} MHz" for d, f in zip(DEPTHS, FREQS)]
bottom = np.zeros(len(rows))
for key, lab in (("R_wire_ohm", "wire (skin and proximity)"), ("R_foil_ohm", "35 um foil"), ("R_magnet_ohm", "plated magnet"), ("R_tissue_ohm", "tissue (muscle)"),
                 ("R_tank_estimate_ohm", "capacitors and joints (estimate)")):
    v = np.array([r[key] for r in rows]) * 1e3
    ax.bar(labels, v, bottom=bottom, label=lab)
    bottom += v
ax.plot(labels, np.array(b["coil_resistance_total_ohm"]) * 1e3, "kx", ms=9, label="design basis (layered model)")
ax.set(ylabel="series resistance (mohm)", title="where the coil loss goes", ylim=(0, 175))
ax.legend(fontsize=7, loc="upper right", ncol=2)
fig.tight_layout()
fig.savefig(HERE / "coil_current_and_loss.png", dpi=110)
plt.close(fig)
rec.figure("coil_current_and_loss.png")

fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))
rg, zg = np.meshgrid(np.linspace(0.05 * mm, 30 * mm, 90), np.linspace(0.5 * mm, 25 * mm, 80), indexing="ij")
_, brm, bzm = rf.fields(*keep["src"], rg.ravel(), zg.ravel())
for ax, both, ttl in ((axs[0], True, "across B0 (y-z plane): B1 perp = |(Br, Bz)|"), (axs[1], False, "along B0 (x-z plane): B1 perp = |Bz|")):
    val = np.hypot(np.abs(brm), np.abs(bzm)) if both else np.abs(bzm)
    cs = ax.contourf(rg / mm, zg / mm, (val.reshape(rg.shape)) * 1e6, levels=[5, 10, 19, 34, 62, 108, 200, 400], cmap="magma", extend="both")
    ax.set(xlabel="distance from the axis (mm)", ylabel="depth below the skin (mm)", title=ttl)
    ax.invert_yaxis()
    fig.colorbar(cs, ax=ax, label="uT per A")
fig.tight_layout()
fig.savefig(HERE / "b1_map.png", dpi=110)
plt.close(fig)
rec.figure("b1_map.png")

fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))
tis = keep["tis"]
ax = axs[0]
cs = ax.contourf(tis["r"] / mm, tis["z"] / mm, (tis["map"] * p_avg / rows[1]["R_total_ohm"]).T, levels=12, cmap="inferno")
ax.set(xlabel="radius (mm)", ylabel="depth (mm)", title=f"point SAR at 1.0 W, {F_REF / 1e6:.2f} MHz, muscle (W/kg)", xlim=(0, 35), ylim=(25, 0))
fig.colorbar(cs, ax=ax)
ax = axs[1]
names = [r["design"].replace(" copper", "").replace(" (width assumed)", "") for r in comb_rows]
ax.barh(names, [r["q_loss_fraction_max"] * 100 for r in comb_rows], color="tab:blue", label="Q loss (%)")
ax.barh(names, [-r["body_current_single_ended_max_A"] * 1e3 for r in comb_rows], color="tab:orange", label="body current, single-ended (mA rms, to the left)")
ax.axvline(5, color="tab:blue", ls="--", lw=0.8)
ax.axvline(-10, color="tab:orange", ls="--", lw=0.8)
ax.set(title="screen: Q loss (%) and body current (mA)", xlim=(-30, 30))
ax.tick_params(axis="y", labelsize=6)
ax.legend(fontsize=6, loc="lower right")
fig.tight_layout()
fig.savefig(HERE / "sar_and_screen.png", dpi=110)
plt.close(fig)
rec.figure("sar_and_screen.png")

rec.note("Evidence class of every output: model (this script), with inputs from the design basis and the engineering estimates listed under inputs. Nothing was built or measured.")
rec.note("The magnet behind the foil is modelled as a continuous plated face (surface impedance of Ni-Cu-Ni on NdFeB); with the foil in place its loss is below 0.1 % of the coil resistance, "
         "so the 0.05 mm joints between the cubes do not matter at RF. Without the foil the result is an estimate for a face without joints.")
rec.note("The 'thick copper' case uses a surface impedance; its check against Dodd and Deeds is recorded under validation, and half its error in resistance bounds the error "
         "of the ratio of foil to thick copper in SNR.")
rec.note("The field on the axis, off the axis, at the screen and at the gradient board is summed over every cell of the solution. Lumped sources (one filament per angular "
         "sector of a wire) are used for the maps in tissue only; their error is recorded under validation.")
rec.write()
log("done")
