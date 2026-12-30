"""b06 - the lateral gradient board: efficiency, resistance, inductance, drive voltage, heating, dB/dt and induced field
(REQ-GRD-001 to -004, REQ-SAF-010).

Geometry as the imaging memo gives it (section 4.6 and its script, read for the dimensions only): rectangular spiral
sections of 8 turns at 0.8 mm pitch, tracks 0.6 x 0.07 mm, in the plane 6.4 mm behind the skin.
  Gx  two sections x = 10..36 mm and -36..-10 mm, y = -30..30 mm, same winding sense (anti-parallel legs at +-10 mm)
  Gy  four quadrant sections x = 1..36 mm, y = 1..30 mm, alternating sense
Own code: Biot-Savart and vector potential of straight segments, partial-inductance sum (bslib, validated in b00).

  A  efficiency dBx/dx and dBx/dy on the axis at 5 / 10 / 15 / 20 mm; the same with the two coils on the two copper
     layers of a real board (they cannot share one plane); check against the two-wire formula
  B  resistance, inductance (free, and with the image in the RF foil as the fast-edge lower bound), voltage for a
     30 us edge at 8 A and 10 A with the tether pair, dissipation, track heating, fault power
  C  largest |B| in tissue per ampere, dB/dt against the ICNIRP 2004 expression, field step and current at the limit
  D  induced electric field in tissue (E = -dA/dt, exact for currents parallel to the skin) against a rheobase of 2 V/m
  E  Lorentz force of the plate field on the board at 8 A
Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_safety/b06_gradient/run.py   (about 10 s, 2 threads)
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
MU0, mm = b.MU0, 1e-3
N_T, PITCH, W_TR, T_CU = 8, 0.8 * mm, 0.6 * mm, 0.07 * mm
RHO_CU = 1.72e-8
Z_BOARD = -6.4 * mm
DEPTHS = (5, 10, 15, 20)
res = {"script": "studies/design_basis/_verify_basis_safety/b06_gradient/run.py"}


def section(x0, x1, y0, y1, sense, z):
    """Segments (start, end) of n concentric rectangular turns; sense +1 = counter-clockwise seen from +z; direction = current."""
    p0, p1 = [], []
    for i in range(N_T):
        a, c_, bb, d = x0 + i * PITCH, y0 + i * PITCH, x1 - i * PITCH, y1 - i * PITCH
        v = np.array([[a, c_, z], [bb, c_, z], [bb, d, z], [a, d, z]])
        if sense < 0:
            v = v[::-1]
        p0.append(v)
        p1.append(np.roll(v, -1, axis=0))
    return np.concatenate(p0), np.concatenate(p1)


def coil(kind, z=Z_BOARD):
    if kind == "Gx":
        parts = [section(10 * mm, 36 * mm, -30 * mm, 30 * mm, +1, z), section(-36 * mm, -10 * mm, -30 * mm, 30 * mm, +1, z)]
    else:
        parts = [section(1 * mm, 36 * mm, 1 * mm, 30 * mm, +1, z), section(-36 * mm, -1 * mm, 1 * mm, 30 * mm, -1, z),
                 section(-36 * mm, -1 * mm, -30 * mm, -1 * mm, +1, z), section(1 * mm, 36 * mm, -30 * mm, -1 * mm, -1, z)]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def efficiency(kind, z=Z_BOARD):
    p0, p1 = coil(kind, z)
    ax = 0 if kind == "Gx" else 1
    e = np.zeros(3)
    e[ax] = 0.25 * mm
    out = []
    for d in DEPTHS:
        p = np.array([0.0, 0.0, d * mm])
        out.append(float((b.seg_b([p + e], p0, p1)[0, 0] - b.seg_b([p - e], p0, p1)[0, 0]) / (2 * e[ax])))
    return np.array(out)


# ------------------------------------------------------------------ A efficiency
A_ = {}
for kind, ref in (("Gx", [9.2, 5.2, 2.6, 1.2]), ("Gy", [16.2, 7.9, 4.2, 2.3])):
    eff = efficiency(kind) * 1e3
    A_[kind] = {"efficiency_mT_per_m_per_A": np.abs(eff).tolist(), "basis_minimum": ref, "ratio_to_basis": (np.abs(eff) / np.array(ref)).tolist(),
                "sign": "positive" if eff[0] > 0 else "negative"}
    print("A", kind, np.round(np.abs(eff), 3), "basis", ref, flush=True)
# two-wire formula for the working legs of Gx: sum over the eight turns at x = 10 + i 0.8 mm (infinite length, no return legs)
tw = [sum(2 * MU0 / math.pi * (10 * mm + i * PITCH) * (d * mm - Z_BOARD) / ((10 * mm + i * PITCH) ** 2 + (d * mm - Z_BOARD) ** 2) ** 2 for i in range(N_T)) * 1e3 for d in DEPTHS]
A_["Gx_two_wire_formula_working_legs_only_mT_per_m_per_A"] = tw
# real board: the two coils overlap in plan, so they lie on the two copper layers; planes for a 1.0, 0.8 and 0.6 mm board whose
# first copper layer is 0.11 mm behind the foil plane at 5.70 mm (35 um foil, 50 um bond, 25 um mask)
layers = {}
for t_board in (1.0, 0.8, 0.6):
    z_near = -(5.70 + 0.035 + 0.05 + 0.025 + 0.035) * mm
    z_far = z_near - (t_board - 0.07) * mm
    for assign, (zx, zy) in (("Gx near the tissue, Gy near the magnet", (z_near, z_far)), ("Gy near the tissue, Gx near the magnet", (z_far, z_near))):
        ex, ey = np.abs(efficiency("Gx", zx)) * 1e3, np.abs(efficiency("Gy", zy)) * 1e3
        layers[f"board {t_board} mm, {assign}"] = {
            "plane_Gx_mm_behind_skin": -zx / mm, "plane_Gy_mm_behind_skin": -zy / mm, "board_back_face_mm_behind_skin": -(z_far / mm) + 0.035 + 0.025,
            "Gx_mT_per_m_per_A": ex.tolist(), "Gy_mT_per_m_per_A": ey.tolist(),
            "Gx_over_basis": (ex / np.array([9.2, 5.2, 2.6, 1.2])).tolist(), "Gy_over_basis": (ey / np.array([16.2, 7.9, 4.2, 2.3])).tolist()}
A_["two_copper_layers"] = layers
for k, v in layers.items():
    print("A", k, "Gx/basis", np.round(v["Gx_over_basis"], 3), "Gy/basis", np.round(v["Gy_over_basis"], 3), "back face %.2f mm" % v["board_back_face_mm_behind_skin"])
res["A_efficiency"] = A_

# ------------------------------------------------------------------ B electrical
B_ = {}
TETHER_R, TETHER_L = 83.5e-3, 1.03e-6          # 2.0 m of AWG 18 pair (system memo; resistance re-derived: 2 x 2 m x 20.9 mohm/m)
T_RISE, T_PULSE = 30e-6, 300e-6
for kind, ref_r, ref_l in (("Gx", 0.98, 8.4), ("Gy", 1.38, 12.5)):
    p0, p1 = coil(kind)
    length = float(np.linalg.norm(p1 - p0, axis=1).sum())
    r20 = RHO_CU * length / (W_TR * T_CU)
    L_free = b.neumann_L(p0, p1, W_TR, T_CU)
    # image in a perfectly conducting sheet 0.7 mm in front of the coil plane (the RF foil at 5.7 mm): lower bound for a fast edge
    q0, q1 = p0.copy(), p1.copy()
    q0[:, 2] += 1.4 * mm
    q1[:, 2] += 1.4 * mm
    both0, both1 = np.concatenate([p0, q1]), np.concatenate([p1, q0])          # image carries the reversed current
    L_pair = b.neumann_L(both0, both1, W_TR, T_CU)
    L_img = L_pair / 2          # L_pair = 2 L - 2 M, so the coil with its image has L - M
    row = {"track_length_m": length, "resistance_at_20_C_ohm": r20, "resistance_at_60_C_ohm": r20 * (1 + 0.0039 * 40), "basis_ohm": ref_r,
           "inductance_free_uH": L_free * 1e6, "imaging_memo_estimate_uH": ref_l,
           "inductance_with_the_image_in_the_RF_foil_uH": L_img * 1e6}
    for cur in (8.0, 10.0):
        row[f"voltage_for_a_30_us_edge_at_{cur:.0f}_A_V"] = {
            "coil alone": L_free * cur / T_RISE + cur * r20, "with the 2 m tether pair": (L_free + TETHER_L) * cur / T_RISE + cur * (r20 + TETHER_R),
            "resistive part": cur * (r20 + TETHER_R), "inductive part": (L_free + TETHER_L) * cur / T_RISE}
        row[f"dissipation_at_{cur:.0f}_A_W"] = cur**2 * r20
    row["rms_current_one_pulse_per_0p44_s_A"] = 8.0 * math.sqrt((T_PULSE + 2 * T_RISE / 3) / 0.437)
    row["average_power_one_pulse_per_0p44_s_W"] = row["rms_current_one_pulse_per_0p44_s_A"] ** 2 * r20
    B_[kind] = row
    print("B", kind, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if not isinstance(v, dict)}, flush=True)
    print("   ", {k: {a: round(x, 2) for a, x in v.items()} for k, v in row.items() if isinstance(v, dict)})
area = W_TR * T_CU
j8, j10 = 8.0 / area, 10.0 / area
cmil = area / 5.067e-10
B_["track"] = {
    "cross_section_mm2": area * 1e6, "current_density_A_per_mm2": {"8 A": j8 * 1e-6, "10 A": j10 * 1e-6},
    "adiabatic_heating_K_per_s": {"8 A": j8**2 * RHO_CU / 3.45e6, "10 A": j10**2 * RHO_CU / 3.45e6},
    "rise_in_one_300_us_pulse_at_8_A_K": j8**2 * RHO_CU / 3.45e6 * T_PULSE,
    "power_per_metre_of_track_at_10_A_W": 100.0 * RHO_CU / area,
    "adiabatic_fusing_time_at_10_A_s_Onderdonk": (cmil / 10.0) ** 2 * math.log10(1 + (1083.0 - 40.0) / (234.0 + 40.0)) / 33.0,
    "note": "Onderdonk's adiabatic estimate (E, formula from memory); on a board the track loses heat to the laminate and survives longer"}
B_["fault_stuck_at_the_limit"] = {"Gx_W": 100.0 * B_["Gx"]["resistance_at_20_C_ohm"], "Gy_W": 100.0 * B_["Gy"]["resistance_at_20_C_ohm"],
                                 "note": "REQ-GRD-004 bounds the current, not its duration; consequences in b04 section F"}
B_["basis"] = "REQ-GRD-003: +-8 A operating, 20 V or more, rise 30 us or less, pulse 300 us; system memo: 11.0 V (x) and 15.3 V (y) at 8 A with the tether"
res["B_electrical"] = B_
print("B track", {k: v for k, v in B_["track"].items() if k != "note"})

# ------------------------------------------------------------------ C field in tissue and dB/dt
xs = np.arange(-45.0, 45.01, 0.5) * mm
ys = np.arange(-40.0, 40.01, 0.5) * mm
X, Y = np.meshgrid(xs, ys, indexing="ij")
tau_ms = T_RISE * 1e3
thr = 20.0 * (1 + 0.36 / tau_ms)
STEP_LIMIT = 0.8 * 20.0 * 0.36e-3
C_ = {"limit": {"perception_threshold_T_per_s_at_30_us": thr, "normal_mode_80_percent_T_per_s": 0.8 * thr, "field_step_limit_for_any_edge_mT": STEP_LIMIT * 1e3,
                "source": "ICNIRP 2004, Health Phys. 87(2):197-216: dB/dt = 20 (1 + 0.36 / tau) T/s, tau in ms, 80 % in normal operation; PDF opened and read by me"}}
D_ = {}
for kind in ("Gx", "Gy"):
    p0, p1 = coil(kind)
    by_depth, amax = {}, {}
    for z in (0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0):
        pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z * mm)], axis=1)
        bm = np.linalg.norm(b.seg_b(pts, p0, p1), axis=1)
        am = np.linalg.norm(b.seg_a(pts, p0, p1), axis=1)
        k = int(np.argmax(bm))
        by_depth[f"{z:g} mm"] = {"largest_B_mT_per_A": float(bm[k] * 1e3), "at_mm": (pts[k] / mm).round(1).tolist()}
        ka = int(np.argmax(am))
        amax[f"{z:g} mm"] = {"largest_A_uT_m_per_A": float(am[ka] * 1e6), "at_mm": (pts[ka] / mm).round(1).tolist()}
    bmax = by_depth["0 mm"]["largest_B_mT_per_A"] * 1e-3
    C_[kind] = {"largest_B_in_tissue_by_depth": by_depth, "largest_B_in_tissue_mT_per_A": bmax * 1e3,
                "dBdt_at_8_A_30_us_T_per_s": bmax * 8.0 / T_RISE, "fraction_of_the_normal_mode_limit": bmax * 8.0 / T_RISE / (0.8 * thr),
                "field_step_at_10_A_mT": bmax * 10.0 * 1e3, "fraction_of_the_step_limit_at_10_A": bmax * 10.0 / STEP_LIMIT,
                "current_at_the_step_limit_A": STEP_LIMIT / bmax}
    a0 = amax["0 mm"]["largest_A_uT_m_per_A"] * 1e-6
    e_field = a0 * 8.0 / T_RISE
    e_lim = 0.8 * 2.0 * (1 + 0.36 / tau_ms)
    D_[kind] = {"largest_vector_potential_in_tissue_by_depth": amax, "induced_E_at_8_A_30_us_V_per_m": e_field,
                "limit_from_a_2_V_per_m_rheobase_normal_mode_V_per_m": e_lim, "fraction": e_field / e_lim,
                "equivalent_loop_radius_2A_over_B_mm": 2 * a0 / bmax / mm}
    print("C", kind, "largest B %.4f mT/A at %s; dB/dt %.1f T/s (%.0f %% of %.0f); step at 10 A %.2f mT = %.0f %% ; limit at %.1f A" % (
        bmax * 1e3, by_depth["0 mm"]["at_mm"], bmax * 8.0 / T_RISE, 100 * bmax * 8.0 / T_RISE / (0.8 * thr), 0.8 * thr, bmax * 1e4, 100 * bmax * 10.0 / STEP_LIMIT, STEP_LIMIT / bmax))
    print("D", kind, "E %.2f V/m against %.1f V/m (%.0f %%)" % (e_field, e_lim, 100 * e_field / e_lim), flush=True)
C_["basis"] = "REQ-SAF-010: 71 / 86 T/s at 8 A and 30 us against 208 T/s; REQ-GRD-004: 10 A is 56 % of the limit for any edge"
D_["note"] = ("the coil currents are parallel to the skin, so E = -dA/dt satisfies the boundary condition of a uniform half space without surface charge. "
              "Rheobase 2 V/m: the value ICNIRP 2004 quotes from a finite-element calculation for whole-body gradient coils; chronaxie 0.36 ms as in its "
              "dB/dt expression (E: my combination of the two)")
res["C_field_in_tissue"] = C_
res["D_induced_field"] = D_

# ------------------------------------------------------------------ E Lorentz force on the board in the plate field
cubes = b.plate_cubes(8, 8)
E_ = {}
for kind in ("Gx", "Gy"):
    p0, p1 = coil(kind)
    F, T, fmax = np.zeros(3), np.zeros(3), 0.0
    fz_abs = 0.0
    for a, c_ in zip(p0, p1):
        n = max(8, int(np.linalg.norm(c_ - a) / (0.5 * mm)))
        s = (np.arange(n) + 0.5) / n
        pts = a[None, :] + s[:, None] * (c_ - a)[None, :]
        bp = b.cuboid_bx(pts, cubes, (b.CUBE,) * 3, b.BR_N52)
        dl = (c_ - a) / n
        df = 8.0 * np.cross(np.broadcast_to(dl, bp.shape), bp)
        F += df.sum(axis=0)
        T += np.cross(pts, df).sum(axis=0)
        fmax = max(fmax, float(np.linalg.norm(df, axis=1).max() / np.linalg.norm(dl)))
        fz_abs += float(np.abs(df[:, 2]).sum())
    E_[kind] = {"net_force_at_8_A_N": F.tolist(), "net_torque_about_the_axis_point_Nm": T.tolist(), "largest_force_per_length_of_track_N_per_m": fmax,
                "sum_of_the_magnitudes_of_the_normal_forces_N": fz_abs, "impulse_of_a_300_us_pulse_mN_s": float(np.linalg.norm(F) * 300e-6 * 1e3)}
    print("E", kind, "net force", np.round(F, 3), "N; torque", np.round(T, 4), "N m; largest %.1f N/m; sum |Fz| %.2f N" % (fmax, fz_abs), flush=True)
E_["field_of_the_plate_at_the_board_plane_T"] = {"centre": float(np.linalg.norm(b.cuboid_bx([[0, 0, Z_BOARD]], cubes, (b.CUBE,) * 3, b.BR_N52))),
                                                 "above the leg at x = 12.8 mm": float(np.linalg.norm(b.cuboid_bx([[12.8 * mm, 0, Z_BOARD]], cubes, (b.CUBE,) * 3, b.BR_N52))),
                                                 "above the return leg at x = 33 mm": float(np.linalg.norm(b.cuboid_bx([[33 * mm, 0, Z_BOARD]], cubes, (b.CUBE,) * 3, b.BR_N52)))}
res["E_lorentz_force"] = E_

res["runtime_s"] = time.time() - t0
b.dump(HERE / "results.json", res)
print("done in %.1f s" % res["runtime_s"])
