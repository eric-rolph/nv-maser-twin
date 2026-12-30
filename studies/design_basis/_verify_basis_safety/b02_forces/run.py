"""b02 - forces of the imaging plate: assembly, retention, pull towards steel, scanner (REQ-PLT-011, -013, REQ-SAF-004, -009).

Method: Akoun-Yonnet closed-form forces between cuboids with parallel polarisation (bslib.ay_force), which is
exact for rigid, uniformly magnetised cubes; cross-checks by surface charge times field (bslib.charge_force).
The chief (c1) and the system memo used magpylib getFT with 3 or 4 cells per edge.

  A  complete plate 8 x 8 x 1, pitch 12.75 mm: force on every cube, sideways force on every chain, loads on the joints
  B  head-to-tail attraction of the end cube to its chain; a cube joining a growing chain
  C  chains pressed in from the centre outwards (same heights as c1): push, sideways force; out-of-plane stability
  D  pull of the head towards a high-permeability half space (image method): face, pole end, side, against distance
  E  the same face-down pull on a steel sheet of finite thickness and permeability (spectral solution of the
     layered problem; validated against D), flux density in the sheet, saturation-consistent estimate
  F  torque and force in a scanner
  G  bond stresses for REQ-PLT-011 and inertial loads of a drop
Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_safety/b02_forces/run.py   (about 2.5 min, 2 threads)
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bslib as b  # noqa: E402

t0 = time.time()
MU0, mm, J = b.MU0, 1e-3, b.BR_N52
A_CUBE = b.CUBE
res = {"script": "studies/design_basis/_verify_basis_safety/b02_forces/run.py",
       "conventions": "x along the magnetisation (B0), y across, z normal to the plate; Br 1.45 T; cubes 12.7 mm on a 12.75 mm pitch; rigid magnetisation"}

NX = NY = 8
C = b.plate_cubes(NX, NY)          # index i * NY + j, i along x
idx = np.arange(NX * NY).reshape(NX, NY)

# ------------------------------------------------------------------ A complete plate
F_cube = np.zeros((NX * NY, 3))
for n in range(NX * NY):
    others = np.delete(np.arange(NX * NY), n)
    F_cube[n] = b.force_between(C[others], J, C[n:n + 1], J)
mag = np.linalg.norm(F_cube, axis=1)
n_max = int(np.argmax(mag))
i_max, j_max = divmod(n_max, NY)
chain_f = np.array([b.force_between(C[np.delete(idx, j, axis=1).ravel()], J, C[idx[:, j]], J) for j in range(NY)])
# joint loads: compression across the head-to-tail joints of a chain = sum of the x forces on the cubes on one side
fx = F_cube[:, 0].reshape(NX, NY)
fy = F_cube[:, 1].reshape(NX, NY)
compress_x = np.array([[-fx[i + 1:, j].sum() for i in range(NX - 1)] for j in range(NY)])          # > 0: joint in compression
tension_y = np.array([-chain_f[:j + 1, 1].sum() for j in range(NY - 1)])                            # > 0: chains pushed apart
fq, tq = b.charge_force(C[np.delete(np.arange(NX * NY), n_max)], J, C[n_max:n_max + 1], J, n_panel=8, n_gauss=10)
res["A_complete_plate"] = {
    "largest_force_on_a_cube_N": float(mag.max()), "cube_index_along_x_and_across": [i_max, j_max], "its_components_N": F_cube[n_max].tolist(),
    "same_by_surface_charge_quadrature_N": float(np.linalg.norm(fq)), "torque_on_that_cube_about_its_centre_Nm": float(np.linalg.norm(tq)),
    "force_on_every_cube_N_x": fx.round(3).tolist(), "force_on_every_cube_N_y": fy.round(3).tolist(),
    "largest_out_of_plane_force_N": float(np.abs(F_cube[:, 2]).max()),
    "sideways_force_on_each_chain_N": chain_f[:, 1].tolist(), "largest_sideways_chain_force_N": float(np.abs(chain_f[:, 1]).max()),
    "compression_of_the_head_to_tail_joints_N_min_max": [float(compress_x.min()), float(compress_x.max())],
    "tension_across_the_joints_between_chains_N_outer_to_centre": tension_y[:4].tolist(),
    "sum_of_all_cube_forces_N": F_cube.sum(axis=0).tolist(),
    "basis": {"plate_cube_force_max_N": 106.4, "plate_chain_side_force_max_N": 85.3},
}
print("A largest cube force %.2f N at (i, j) = (%d, %d), components %s; quadrature %.2f N; torque %.3f N m" % (
    mag.max(), i_max, j_max, np.round(F_cube[n_max], 2), np.linalg.norm(fq), np.linalg.norm(tq)))
print("A chain sideways forces", np.round(chain_f[:, 1], 2), "| x-joint compression %.1f to %.1f N | y-joint tension %s N" % (
    compress_x.min(), compress_x.max(), np.round(tension_y[:4], 1)))

# ------------------------------------------------------------------ B head-to-tail attraction
chain = C[idx[:, 0]]
pull_end = -b.force_between(chain[:NX - 1], J, chain[NX - 1:], J)[0]          # end cube at its 0.05 mm joint
join = {}
for k in range(1, NX):
    join[f"cube {k + 1} joining a chain of {k}"] = float(-b.force_between(chain[:k], J, chain[k:k + 1], J)[0])
gap_scan = {}
for gap_mm in (0.0005, 0.02, 0.05, 0.10, 0.5, 1.0, 2.0, 5.0):
    tgt = chain[NX - 1:].copy()
    tgt[0, 0] += gap_mm * mm - 0.05 * mm
    gap_scan[f"{gap_mm} mm"] = float(-b.force_between(chain[:NX - 1], J, tgt, J)[0])
res["B_head_to_tail"] = {"pull_to_take_the_end_cube_off_a_chain_of_eight_N": float(pull_end), "attraction_while_a_chain_is_built_N": join,
                         "end_cube_against_its_gap_N": gap_scan, "basis": {"plate_chain_end_cube_pull_N": 110.5}}
print("B end cube pull %.2f N; joining %s" % (pull_end, {k: round(v, 1) for k, v in join.items()}))

# ------------------------------------------------------------------ C chain insertion from the centre outwards
order = (3, 4, 2, 5, 1, 6, 0, 7)
heights = (40, 30, 20, 15, 12, 9, 6, 4, 2, 1, 0.5, 0.0)
ins = {"push_N": 0.0, "lateral_N": 0.0, "at": None}
placed, per_chain = [], {}
for j in order:
    if placed:
        src = C[idx[:, placed].ravel()]
        worst = (0.0, 0.0, None)
        for hgt in heights:
            tgt = C[idx[:, j]].copy()
            tgt[:, 2] -= hgt * mm
            f = b.force_between(src, J, tgt, J)
            if -f[2] > ins["push_N"]:
                ins["push_N"], ins["at"] = float(-f[2]), f"chain {j} at {hgt} mm"
            ins["lateral_N"] = max(ins["lateral_N"], float(np.hypot(f[0], f[1])))
            if -f[2] > worst[0]:
                worst = (float(-f[2]), float(np.hypot(f[0], f[1])), hgt)
        per_chain[f"chain {j}"] = {"largest_push_N": worst[0], "at_height_mm": worst[2]}
    placed.append(j)
# out-of-plane stability in the finished plate: force on a part displaced by 0.1 mm along z, per mm
stab = {}
for label, sel in (("corner cube", [idx[0, 0]]), ("centre cube", [idx[3, 3]]), ("outer chain", idx[:, 0].tolist()), ("inner chain", idx[:, 3].tolist())):
    rest = np.setdiff1d(np.arange(NX * NY), sel)
    tgt = C[sel].copy()
    tgt[:, 2] += 0.1 * mm
    stab[label] = float(b.force_between(C[rest], J, tgt, J)[2] / 0.1)          # N per mm; > 0: pushed further out
grow = {}
for dz in (0.5, 1, 2, 4, 6, 9, 12):
    tgt = C[idx[:, 0]].copy()
    tgt[:, 2] += dz * mm
    grow[f"{dz} mm"] = float(b.force_between(C[idx[:, 1:].ravel()], J, tgt, J)[2])
res["C_chain_insertion"] = {"order": list(order), "heights_mm": list(heights), "largest_push_against_insertion_N": ins["push_N"], "where": ins["at"],
                            "largest_sideways_force_N": ins["lateral_N"], "per_chain": per_chain,
                            "out_of_plane_stiffness_N_per_mm_positive_means_unstable": stab,
                            "outer_chain_pushed_out_of_plane_N_against_displacement": grow,
                            "basis": {"plate_chain_insertion_push_max_N": 25.6, "sideways_N": 85.3}}
print("C push %.2f N (%s), lateral %.2f N; out-of-plane stiffness N/mm %s" % (ins["push_N"], ins["at"], ins["lateral_N"], {k: round(v, 2) for k, v in stab.items()}))

# ------------------------------------------------------------------ D pull towards an ideal half space
x_face = NX * 12.75 * mm / 2 - 0.025 * mm          # outer pole face
y_face = NY * 12.75 * mm / 2 - 0.025 * mm
z_face, z_back = -7.0 * mm, -7.0 * mm - A_CUBE
Jv = np.full(NX * NY, J)


def pull(axis, plane):
    ci, ji = b.mirror(C, Jv, axis, plane)
    return b.force_between(ci, ji, C, Jv)


D = {"face_towards_steel_N": {}, "pole_end_towards_steel_N": {}, "side_towards_steel_N": {}, "back_towards_steel_N": {}}
for gap in (0.5, 2.0, 2.6, 5.0, 7.0, 10.0, 15.0, 22.0, 30.0, 35.0, 40.0, 50.0):
    D["face_towards_steel_N"][f"{gap} mm"] = float(pull(2, z_face + gap * mm)[2])
    D["pole_end_towards_steel_N"][f"{gap} mm"] = float(pull(0, x_face + gap * mm)[0])
    D["side_towards_steel_N"][f"{gap} mm"] = float(pull(1, y_face + gap * mm)[1])
    D["back_towards_steel_N"][f"{gap} mm"] = float(-pull(2, z_back - gap * mm)[2])
# cross-check of the face-down value at the wall distance by surface charges on the real cubes in the field of the images
ci, ji = b.mirror(C, Jv, 2, z_face + 7.0 * mm)
fq7, _ = b.charge_force(ci, ji, C, Jv, n_panel=2, n_gauss=6)
ci, ji = b.mirror(C, Jv, 0, x_face + 5.0 * mm)
fq5, _ = b.charge_force(ci, ji, C, Jv, n_panel=3, n_gauss=6)
D["cross_check_surface_charge_N"] = {"face 7.0 mm": float(fq7[2]), "pole end 5.0 mm": float(fq5[0])}
head_weight = 1.54 * 9.81
D["closed_head_worst_cases_N"] = {
    "face down, skin plane on steel (7.0 mm, as the basis)": D["face_towards_steel_N"]["7.0 mm"],
    "pole end at the smallest wall of REQ-SAF-003 (5.0 mm)": D["pole_end_towards_steel_N"]["5.0 mm"],
    "side or back at the smallest wall of REQ-SAF-003 (2.6 mm)": [D["side_towards_steel_N"]["2.6 mm"], D["back_towards_steel_N"]["2.6 mm"]],
    "pole end in the housing as drawn, 126 mm long (12.0 mm)": float(pull(0, x_face + 12.0 * mm)[0]),
    "side in the housing as drawn, 118 mm wide (8.0 mm)": float(pull(1, y_face + 8.0 * mm)[1]),
    "back in the housing as drawn, 38 mm deep (18.3 mm)": float(-pull(2, z_back - 18.3 * mm)[2]),
    "weight_of_the_head_N": head_weight}
D["holster_35_mm_N"] = {"face": D["face_towards_steel_N"]["35.0 mm"], "pole end": D["pole_end_towards_steel_N"]["35.0 mm"],
                        "side": D["side_towards_steel_N"]["35.0 mm"], "back": D["back_towards_steel_N"]["35.0 mm"]}
D["finger_15_mm_between_face_and_steel_N"] = D["face_towards_steel_N"]["22.0 mm"]
D["basis"] = {"safe_pull_to_steel_table_N": 255.0, "holster_pull_N": 36.0}
res["D_pull_to_ideal_half_space"] = D
print("D face-down:", {k: round(v, 1) for k, v in D["face_towards_steel_N"].items()})
print("D pole end:", {k: round(v, 1) for k, v in D["pole_end_towards_steel_N"].items()})
print("D side:", {k: round(v, 1) for k, v in D["side_towards_steel_N"].items()})
print("D back:", {k: round(v, 1) for k, v in D["back_towards_steel_N"].items()})
print("D cross-check", D["cross_check_surface_charge_N"])

# ------------------------------------------------------------------ E steel sheet of finite thickness and permeability
xs = (np.arange(NX) - (NX - 1) / 2) * 12.75 * mm
ys = (np.arange(NY) - (NY - 1) / 2) * 12.75 * mm


def spectrum(kx, ky, gap):
    """S(k) / (J / mu0): transform of the pole-face charges, propagated to the steel surface at distance gap from the face."""
    k = np.sqrt(kx**2 + ky**2)
    k = np.maximum(k, 1e-9)
    X = sum(np.exp(-1j * kx * (x0 + A_CUBE / 2)) - np.exp(-1j * kx * (x0 - A_CUBE / 2)) for x0 in xs)
    Y = sum(np.exp(-1j * ky * y0) for y0 in ys) * A_CUBE * np.sinc(ky * A_CUBE / (2 * math.pi))
    Z = (np.exp(-k * gap) - np.exp(-k * (gap + A_CUBE))) / k
    return X * Y * Z, k


def gamma(k, t, mur):
    if mur is None:
        return np.ones_like(k)
    q = np.exp(-2 * k * t) * (mur - 1) / (mur + 1) if t is not None else 0.0
    return (mur * (1 - q) - (1 + q)) / (mur * (1 - q) + (1 + q))


def sheet_force(gap, t=None, mur=None, kmax=None, dk=2.0):
    kmax = kmax or min(20.0 / gap, 9000.0)
    k1 = (np.arange(int(kmax / dk)) + 0.5) * dk
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    S, k = spectrum(KX, KY, gap)
    return float(4 * (J / MU0) ** 2 * MU0 / 2 * np.sum(gamma(k, t, mur) * np.abs(S) ** 2) * dk * dk / (2 * math.pi) ** 2)


def sheet_flux_density(gap, t, mur, n=768, dx=1.25e-3):
    """Largest thickness-averaged in-plane flux density in the sheet (linear material)."""
    k1 = 2 * math.pi * np.fft.fftfreq(n, dx)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    S, k = spectrum(KX, KY, gap)
    q = np.exp(-2 * k * t) * (mur - 1) / (mur + 1)
    c = 2 * (J / MU0) * S / (2 * k) / ((1 + q) + mur * (1 - q))
    kt = k * t
    phi_avg = c * (-np.expm1(-kt) + q * np.expm1(kt)) / kt
    bx = np.fft.ifft2(-1j * KX * MU0 * mur * phi_avg) / dx**2
    by = np.fft.ifft2(-1j * KY * MU0 * mur * phi_avg) / dx**2
    return float(np.sqrt(np.abs(bx) ** 2 + np.abs(by) ** 2).max())


# B-H points of a low-carbon steel: flux densities of the XC06 sheet quoted in _verify_magnet_system.md; the field
# values 1, 2.5, 5, 10, 25, 50, 100, 300, 1000 A/cm are my assumption for its nine columns (E)
BH_H = np.array([100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 30000.0, 100000.0])
BH_B = np.array([0.32, 1.29, 1.49, 1.61, 1.73, 1.85, 2.00, 2.17, 2.25])


def secant_mur(bmax):
    """Secant permeability at the flux density bmax on the curve above (beyond the table: mu0 slope)."""
    if bmax <= BH_B[0]:
        return BH_B[0] / (MU0 * BH_H[0])
    if bmax >= BH_B[-1]:
        h = BH_H[-1] + (bmax - BH_B[-1]) / MU0
    else:
        h = float(np.exp(np.interp(bmax, BH_B, np.log(BH_H))))
    return bmax / (MU0 * h)


E = {"validation_gamma_1_against_images_N": {}, "linear_sheet_N": {}, "saturation_consistent": {}}
for gap in (7.0, 35.0):
    E["validation_gamma_1_against_images_N"][f"{gap} mm"] = [sheet_force(gap * mm), D["face_towards_steel_N"][f"{gap} mm"]]
    for t_mm in (1.0, 3.0, 10.0):
        for mur in (100.0, 300.0, 1000.0, 3000.0):
            E["linear_sheet_N"][f"gap {gap} mm, sheet {t_mm} mm, mu_r {mur:.0f}"] = sheet_force(gap * mm, t_mm * mm, mur)
    E["linear_sheet_N"][f"gap {gap} mm, half space, mu_r 300"] = sheet_force(gap * mm, None, 300.0)
    for t_mm in (1.0, 3.0, 10.0):
        # largest sheet flux density if the sheet were ideal, then the self-consistent uniform secant permeability
        b_ideal = sheet_flux_density(gap * mm, t_mm * mm, 1e5)
        lo, hi = 2.0, 1e5
        for _ in range(26):
            mid = math.sqrt(lo * hi)
            if secant_mur(sheet_flux_density(gap * mm, t_mm * mm, mid)) > mid:
                lo = mid
            else:
                hi = mid
        mur_sc = math.sqrt(lo * hi)
        E["saturation_consistent"][f"gap {gap} mm, sheet {t_mm} mm"] = {
            "largest_sheet_flux_density_if_ideal_T": b_ideal, "self_consistent_secant_mu_r": mur_sc,
            "largest_sheet_flux_density_T": sheet_flux_density(gap * mm, t_mm * mm, mur_sc),
            "pull_lower_estimate_N": sheet_force(gap * mm, t_mm * mm, mur_sc), "pull_ideal_N": D["face_towards_steel_N"][f"{gap} mm"]}
        print("E gap %.0f mm, sheet %.0f mm:" % (gap, t_mm), {k: round(v, 2) for k, v in E["saturation_consistent"][f"gap {gap} mm, sheet {t_mm} mm"].items()}, flush=True)
E["note"] = ("linear_sheet: exact for a sheet of uniform permeability. saturation_consistent: the whole sheet is given the secant permeability "
             "that its most loaded spot has on the B-H curve, which understates the pull; the true value lies between that and the ideal value")
res["E_real_sheet"] = E
print("E validation", E["validation_gamma_1_against_images_N"])

# ------------------------------------------------------------------ F scanner
m = b.dipole_moment(C, (A_CUBE,) * 3, J)
res["F_scanner"] = {"dipole_moment_Am2": m, "torque_Nm": {"1.5 T": m * 1.5, "3 T": m * 3.0}, "force_in_fringe_gradient_N": {"3 T/m": m * 3.0, "8 T/m": m * 8.0},
                    "weight_of_the_magnet_N": 0.984 * 9.81, "basis": {"safe_torque_in_1p5T_scanner_N_m": 227.0},
                    "note": "rigid moment; N52 has HcJ of 875 kA/m or more (1.1 T), so a 1.5 T field against the magnetisation would also demagnetise it"}
print("F moment %.2f A m2, torque %.1f N m at 1.5 T" % (m, m * 1.5))

# ------------------------------------------------------------------ G bond stresses and drop
face_mm2 = 12.7**2
chain_side_mm2 = (NX * 12.75 - 0.05) * 12.7
G = {
    "REQ_PLT_011_loads": {
        "2 x 107 N on one cube face of 161.3 mm2, MPa": 2 * 107.0 / face_mm2,
        "2 x 86 N on the side or the floor face of a chain (1,295 mm2), MPa": 2 * 86.0 / chain_side_mm2},
    "loads_in_the_finished_plate": {
        "largest tension across a joint between chains (centre joint), N and MPa": [float(tension_y[3]), float(tension_y[3] / chain_side_mm2)],
        "sideways force on the corner cube over its side face, N and MPa": [float(abs(fy[0, 0])), float(abs(fy[0, 0]) / face_mm2)],
        "compression of a head-to-tail joint, N and MPa": [float(compress_x.max()), float(compress_x.max() / face_mm2)],
        "chain pushed out of plane, largest, N and MPa over its two side faces": [float(max(grow.values())), float(max(grow.values()) / (2 * chain_side_mm2))]},
    "adhesive_strength_MPa": {
        "short-term overlap shear of structural epoxies on metal": [20.0, 36.0],
        "source": "search-result summaries of makers' data sheets (24 MPa for a two-part epoxy, 36 MPa for a magnet-bonding film); the sheets "
                  "returned 403 to me: UNVERIFIED in the primary",
        "sustained-load allowance assumed, 10 % of short-term (E)": [2.0, 3.6]},
    "drop_1_m": {
        "velocity_m_per_s": math.sqrt(2 * 9.81 * 1.0),
        "deceleration_g_for_a_stopping_distance_of_1_2_5_mm": [1000.0 / s for s in (1.0, 2.0, 5.0)],
        "inertial_force_on_one_cube_N": [15.37e-3 * 9.81 * 1000.0 / s for s in (1.0, 2.0, 5.0)],
        "inertial_force_on_the_cassette_N": [0.984 * 9.81 * 1000.0 / s for s in (1.0, 2.0, 5.0)],
        "cassette_force_over_its_face_MPa": [0.984 * 9.81 * 1000.0 / s / (101.95**2) for s in (1.0, 2.0, 5.0)],
        "cassette_force_over_one_pole_end_wall_MPa": [0.984 * 9.81 * 1000.0 / s / (101.95 * 12.7) for s in (1.0, 2.0, 5.0)],
        "note": "E: constant deceleration over the stopping distance; a polycarbonate corner on hardwood stops in a few millimetres"}}
G["margins"] = {"REQ-PLT-011 cube load against short-term strength": [20.0 / G["REQ_PLT_011_loads"]["2 x 107 N on one cube face of 161.3 mm2, MPa"],
                                                                      36.0 / G["REQ_PLT_011_loads"]["2 x 107 N on one cube face of 161.3 mm2, MPa"]],
                "REQ-PLT-011 cube load against the sustained allowance": [2.0 / G["REQ_PLT_011_loads"]["2 x 107 N on one cube face of 161.3 mm2, MPa"],
                                                                          3.6 / G["REQ_PLT_011_loads"]["2 x 107 N on one cube face of 161.3 mm2, MPa"]]}
res["G_retention_and_drop"] = G
print("G", {k: round(v, 3) for k, v in G["REQ_PLT_011_loads"].items()}, G["margins"])

res["runtime_s"] = time.time() - t0
b.dump(HERE / "results.json", res)
print("done in %.1f s" % res["runtime_s"])
