"""s5 - trips of the head: stuck transmitter, gradient channel at its limits, what each trip must hold.

Design-basis update 2, part "head electrical", task 5.  The three-dimensional heat model of study S09
(finite volumes, head on layered perfused tissue) is imported and run for the stack of the re-issue
DB-2026-12-29-R1: wire centre 1.33 mm behind the skin, gradient board at 6.24 mm, walls 5.3 and 2.9 mm,
front cast solid in the former compound (REQ-RFC-020).  The problem is linear: every case below is a sum
of steady unit responses and of step responses of three heat sources (coil wire, Gx tracks, Gy tracks).

  A  the start of every fault: the hottest state the face trip tolerates (face at 41.5 C)
  B  transmitter stuck at the hardware bound of the peak power: face against time for a cut after a
     given energy; the largest energy that keeps 43 C; what 30 J leaves
  C  a gradient channel held at its peak limit until the r.m.s. trip acts: face and board
  D  both gradient channels at the r.m.s. limit without end, on top of a head that already stands at
     its normal-use limit, with the face trip taken as failed: the limit that keeps 43 C
  E  the same commands with the face trip working: when it acts and what the face reaches afterwards;
     what the sensor in the wire plane reads against the hottest point of the face
  F  sensitivities: front left as plastic or hollow; lower RF limits (the other part of update 2
     decides the front and the RF limit)
  G  the chosen limits on the front that the other part of update 2 chose (cast skin, ceramic
     spreader sheet, foam backing, compact housing), and where the trip sensor stands there

Run:   python studies/design_basis/update_2/electrical/s5_trips/run.py            about 11 min, one thread, 2 GB
       python studies/design_basis/update_2/electrical/s5_trips/run.py --quick    coarse grid, under a minute
       python studies/design_basis/update_2/electrical/s5_trips/run.py --check    full run compared with results.json
Nothing here has been built or measured.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"                # one thread: the machine is shared, and a record does not depend on the thread count

import numpy as np  # noqa: E402
from scipy.special import erfc  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _common as cm  # noqa: E402

rec = cm.Record("U2-ELE-s5", "Trips of the head: stuck transmitter, gradient channel at its limits, what each trip holds", __file__)
QUICK = rec.quick
b, b_src = cm.reissue_basis()
rec.source("design basis, re-issue", b_src)
d09, s09_src = cm.use_study("S09_head_thermal", ("fv3d.py", "head.py"))
rec.source("study S09 (finite-volume solver and head model)", s09_src)
import fv3d as fv  # noqa: E402
from head import MATERIALS, Head, Spec  # noqa: E402

first = cm.yaml.safe_load((cm.reissue_root() / "studies" / "design_basis" / "_chief" / "first_issue" / "design_basis.yaml").read_text(encoding="utf-8"))
MM = 1e-3
REFINE = 0.3 if QUICK else 0.5
T_BLOOD, T_ROOM = 37.0, 25.0
C0 = 273.15
T_NORMAL, T_NEVER = b["safe_face_temperature_max_K"] - C0, b["safe_face_temperature_never_exceed_K"] - C0
T_TRIP_HI = b["safe_face_trip_K"] - C0 + b["safe_face_trip_tolerance_K"]
P_RF, P_RF_LONG, P_HEAD = b["rf_average_power_limit_W"], b["rf_average_power_limit_long_session_W"], b["sys_head_power_avg_budget_W"]
P_PEAK_MAX, P_PEAK_MIN = b["rf_peak_power_max_W"], b["rf_peak_power_min_W"]
I_PEAK = b["grad_current_hardware_limit_A"]
R_GRAD = dict(Gx=b["grad_resistance_model_ohm"][0], Gy=b["grad_resistance_model_ohm"][1])
# what the basis does not carry as keys: outline of the housing and of the boards, the gradient sections (inputs of S09, from its record)
EXTRA = dict(housing=(0.126, 0.118, 0.038), former_diameter=0.044, board_outline=(0.082, 0.106), fe_board=(0.060, 0.045, 0.0016), tray_wall=0.002,
             grad_x_section=(0.010, 0.036, -0.030, 0.030), grad_y_section=(0.001, 0.036, 0.001, 0.030), grad_band=8 * 0.8e-3)
P_BOARD = 0.10
P_FE = P_HEAD - P_RF - P_BOARD
rec.input("outline of housing, former, boards and gradient sections, m", EXTRA, "inputs of S09 (DESIGN_BASIS.md 3.2, second verification, imaging memo 4.6); not keys of the basis")
rec.input("heat outside the coil: front-end board, gradient board in normal use, W", [P_FE, P_BOARD], "head budget of the basis less its RF limit, shared as S09 shares it (system memo 4.2)")
rec.input("room and blood temperature, C", [T_ROOM, T_BLOOD], "S09 (system memo 4.3)")
rec.input("grid factor (S09 runs 0.75; 0.5 here, 0.3 in the quick run)", REFINE, "this study; checked against the grids of S09 below")
rec.input("materials of the head model, W/m/K and J/m3/K", {k: v for k, v in MATERIALS.items()}, "S09 head.py (E; magnet from the data sheet read by the second verification)")


def spec(bas, **kw):
    kw = {**EXTRA, **kw}
    return Spec(cube=bas["plate_cube_edge_m"], pitch=bas["plate_pitch_m"], n_along=bas["plate_cubes_along_b0_count"], n_across=bas["plate_cubes_across_count"],
                face_to_skin=bas["plate_face_to_skin_m"], cover=bas["head_cover_thickness_m"], wire_centre=bas["coil_wire_centre_to_skin_m"],
                wire_diameter=bas["coil_wire_diameter_m"], coil_r_in=bas["coil_radius_inner_m"], coil_r_out=bas["coil_radius_outer_m"],
                coil_turns=bas["coil_turns_count"], shield_behind_coil=bas["rf_shield_behind_coil_m"], shield_copper=bas["rf_shield_copper_thickness_min_m"],
                board_behind_skin=bas["grad_board_behind_skin_m"], wall_pole=bas["safe_wall_pole_end_min_m"], wall_other=bas["safe_wall_other_faces_min_m"],
                refine=kw.pop("refine", REFINE), **kw)


class Obs(dict):
    """Named arrays that add and scale: the temperature seen through a fixed set of read-outs."""

    def __add__(self, other):
        return Obs({k: v + other[k] for k, v in self.items()})

    def __rmul__(self, c):
        return Obs({k: c * v for k, v in self.items()})

    __mul__ = __rmul__


SENSORS = ["wire plane, between two turns", "back of the former, under the winding", "on the gradient board, over the Gx tracks", "on the gradient board, over the Gy tracks"]
SOURCES = ["coil", "Gx tracks", "Gy tracks"]


class Model:
    def __init__(self, bas, built=None, **kw):
        self.spec = s = built[0] if built else spec(bas, **kw)
        self.h = h = built[1] if built else Head(s)
        g, z, rt = h.g, h.z, s.turn_radii
        gx, gy, band = s.grad_x_section, s.grad_y_section, s.grad_band
        z_board = 0.5 * (z["foil"] - 0.1 * MM + z["mag"] + 0.2 * MM)
        pts = [(0.5 * (rt[1] + rt[2]), 0.0, -s.wire_centre), (rt[2], 0.0, z["foil"] + 0.2 * MM), (gx[0] + 0.5 * band, 0.0, z_board), (gy[0] + 0.5 * band, 0.5 * (gy[2] + gy[3]), z_board)]
        self.w = [g.point_weights(p) for p in pts]
        self.board_idx = g.idx[h.board]
        self.coil_idx = g.idx[h.coil]
        self.st, self.step, self.times = {}, {}, None

    def see(self, u):
        h = self.h
        return Obs(face=h.face(u), sens=np.array([float(u[i] @ w) for i, w in self.w]), board=np.array([u[self.board_idx].max()]), coil=np.array([u[self.coil_idx].max()]))

    def steady(self, names):
        g = self.h.g
        for n in names:
            if n not in self.st:
                self.st[n] = self.see(g.steady(g.rhs[n]))
        return self.st

    def march(self, lad, names=SOURCES):
        """Step responses of the named sources (1 W switched on at t = 0), read out at every step of the ladder."""
        g = self.h.g
        names = list(names)
        self.times = np.array([0.0] + [t for t, _ in lad])
        out = {n: [] for n in names}
        g.transient([(g.rhs[n], None) for n in names], lad, lambda i, u, t: out[names[i]].append(self.see(u)))
        self.step = {n: {k: np.array([o[k] for o in out[n]]) for k in out[n][0]} for n in names}

    def response(self, name, t):
        """Step response of one source at the times t (interpolated in the root of time, in which a conduction response is smooth)."""
        t = np.atleast_1d(np.asarray(t, float))
        rt, rt0 = np.sqrt(np.maximum(t, 0.0)), np.sqrt(self.times)
        j = np.clip(np.searchsorted(rt0, rt) - 1, 0, len(rt0) - 2)
        f = np.clip((rt - rt0[j]) / (rt0[j + 1] - rt0[j]), 0.0, 1.0)
        return Obs({k: v[j] * (1 - f)[:, None] + v[j + 1] * f[:, None] for k, v in self.step[name].items()})

    def normal(self, p_rf, p_fe=P_FE, p_board=P_BOARD, t_room=T_ROOM):
        r = self.steady(["blood", "room", "coil", "front-end", "board, even"])
        return T_BLOOD * r["blood"] + t_room * r["room"] + p_rf * r["coil"] + p_fe * r["front-end"] + p_board * r["board, even"]

    def rf_for_face(self, level, **kw):
        lo, hi = 0.0, 30.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if self.normal(mid, **kw)["face"].max() < level else (lo, mid)
        return 0.5 * (lo + hi)


def ladder(dt0, t_end, per=6):
    out, t, dt = [], 0.0, dt0
    while t < t_end * (1 - 1e-9):
        for _ in range(per):
            t += dt
            out.append((t, 1))
            if t >= t_end * (1 - 1e-9):
                break
        dt *= 2.0
    return out


def fmax(o):
    return o["face"].max(axis=-1)


# ====================================================================================================== solver checks
rec.say("solver checks")
# 1 the solver on a closed form: a half space with a flux switched on (the first cell carries the source)
kt, capt, q0, h0 = 0.5, 3.6e6, 2000.0, 0.0001
zl = fv.lines([0.0, h0, 0.006, 0.08], lambda z: h0 if z < h0 else (0.00025 if z < 0.006 else 0.002))
g1 = fv.FV3D([0.0, 1.0], [0.0, 1.0], zl)
g1.paint(np.ones(g1.shape, dtype=bool), name="slab", k=kt, cap=capt)
g1.source("flux", g1.Z < h0)
g1.film(np.ones(g1.shape, dtype=bool), 2, +1, None, "far")
g1.assemble()
got = {}
g1.transient([(q0 * g1.rhs["flux"], None)], ladder(0.01, 300.0), lambda i, u, t: got.__setitem__(round(t, 6), float(u[1])))
alpha, z1 = kt / capt, g1.c[2][1]


def half_space(t, z):
    return q0 / kt * (2 * math.sqrt(alpha * t / math.pi) * math.exp(-z * z / (4 * alpha * t)) - z * erfc(z / (2 * math.sqrt(alpha * t))))


for t_chk in (0.42, 7.62, 122.82):
    t_key = min(got, key=lambda t: abs(t - t_chk))
    rec.validate(f"half space with a flux switched on, temperature rise 0.2 mm deep after {t_key:.2f} s (K)", got[t_key], half_space(t_key, z1), 0.02 if t_key < 1.0 else 0.01,
                 "closed form 2 q sqrt(a t / pi) / k exp(-z^2 / 4 a t) - q z erfc(z / 2 sqrt(a t)) / k")
# 2 this driver against S09: the head of the first issue (hollow front, former 2 W/m/K) on the 0.5 grid of S09's grid study.  S09 is being run
# again for the re-issue while this is written, so the reference values of its committed run are quoted here with their origin.
S09_REF = dict(commit="550fa54", basis_sha256="537b3af19fe9f132fa8f5f7cf0e7946ca3c20aeb97ce30dce4d09e4a83a5482e",
               grid_study_face_rise_K_per_W={"refine 0.5": 7.181605985733727, "refine 0.75": 7.094519933505733, "refine 1": 7.083686685963021},
               transmitter_stuck_at_100_W_from_a_face_at_41_C=dict(face_after_30_J_C=42.274281529877996, energy_that_keeps_43C_J=46.40960693359375),
               gx_at_10_A_from_a_face_at_41_C_face_43C_after_s=14.538672336020053)
rec.input("reference values of the committed run of S09", S09_REF, "record of S09 (studies/validation/S09_head_thermal/results.json at the named commit of its branch): head of "
          "the first issue, hollow front, former 2 W/m/K, study grid 0.75")
first_sha = cm.sha256_file(cm.reissue_root() / "studies" / "design_basis" / "_chief" / "first_issue" / "design_basis.yaml")
rec.validate("the first issue of the basis kept by the re-issue is the file S09 ran on (SHA-256 equal: 1)", float(first_sha == S09_REF["basis_sha256"]), 1.0, 0.0,
             "basis_sha256 of the record of S09")
m09 = None
FINE = 0.75                                                              # the study grid of S09: used here for the short pulse of the stuck transmitter
if not QUICK:
    m09c = Model(first, front="hollow", former_k=2.0, refine=0.5)
    rise = float(m09c.steady(["coil"])["coil"]["face"].max())
    del m09c
    m09 = Model(first, front="hollow", former_k=2.0, refine=FINE)
    rec.validate("face rise per watt in the wire, head of the first issue with a hollow front, on the study grid of S09 (K/W)",
                 float(m09.steady(["coil"])["coil"]["face"].max()), S09_REF["grid_study_face_rise_K_per_W"]["refine 0.75"], 2e-3, "record of S09, grid study")
    rec.validate("face rise per watt in the wire, head of the first issue with a hollow front, on the 0.5 grid (K/W)", rise, S09_REF["grid_study_face_rise_K_per_W"]["refine 0.5"],
                 2e-3, "record of S09, grid study (the same solver and head model, driven by this study)")
    rec.validate("the same against the finest grid of S09 (K/W)", rise, S09_REF["grid_study_face_rise_K_per_W"]["refine 1"], 0.02, "record of S09, refine 1: 2.1 times the cells of its study grid")

# ====================================================================================================== the head of the re-issue
rec.say("the head of the re-issue")
LAD = ladder(0.01, 600.0 if QUICK else 7200.0)
CASES = {"re-issue: front cast solid in the former compound (2 W/m/K)": dict(front="solid", front_extent="face", former_k=b["coil_former_conductivity_min_W_per_m_K"],
                                                                           front_k=b["coil_former_conductivity_min_W_per_m_K"])}
if not QUICK:
    CASES["front solid in housing plastic"] = dict(front="solid", front_extent="face", former_k=b["coil_former_conductivity_min_W_per_m_K"])
    CASES["front hollow"] = dict(front="hollow", former_k=b["coil_former_conductivity_min_W_per_m_K"])
models, reached = {}, {}
for name, kw in CASES.items():
    m = Model(b, **kw)
    m.steady(["blood", "room", "coil", "front-end", "board, even", "Gx tracks", "Gy tracks"])
    m.march(LAD)
    models[name] = m
    rec.say(f"  {name}: {m.h.g.n} unknowns; face at the RF limit {fmax(m.normal(P_RF)):.2f} C; rise per watt in the wire {m.st['coil']['face'].max():.2f} K/W, "
            f"in the Gx tracks {m.st['Gx tracks']['face'].max():.2f}, Gy {m.st['Gy tracks']['face'].max():.2f}")
    for src in ([] if (QUICK or name != next(iter(CASES))) else SOURCES):   # after two hours the step response must be near the steady response
        rec.validate(f"step response of '{src}' after {LAD[-1][0]:.0f} s against its steady state, {name.split(':')[0]} (face, K/W)", float(m.step[src]["face"][-1].max()),
                     float(m.st[src]["face"].max()), 0.06, "steady solve of the same model; the plate is still warming, which the tolerance allows for")
    reached[name] = {src: float(m.step[src]["face"][-1].max() / m.st[src]["face"].max()) for src in SOURCES}
rec.output("share_of_the_steady_response_reached_after_the_run", reached)
REF = next(iter(models))
REF_FINE = REF.split(":")[0] + ", study grid of S09 (0.75)"
fine = {}
if m09 is not None:
    m09.steady(["blood", "room", "coil", "front-end", "board, even", "Gx tracks", "Gy tracks"])
    m09.march(ladder(0.01, 120.0))
    fine["head of the first issue, hollow front (case of S09)"] = m09
    mf = Model(b, refine=FINE, **CASES[REF])                                # the head of the re-issue on the finer grid, for the short pulse only
    mf.steady(["blood", "room", "coil", "front-end", "board, even"])
    mf.march(ladder(0.01, 120.0), ["coil"])
    fine[REF_FINE] = mf
    rec.say(f"  finer grid: {mf.h.g.n} unknowns; rise per watt in the wire {mf.st['coil']['face'].max():.2f} K/W (0.5 grid {models[REF].st['coil']['face'].max():.2f})")


def start_state(m, level):
    """Normal operation with the RF power that puts the hottest point of the face at `level`."""
    p = m.rf_for_face(level)
    return p, m.normal(p)


def pulse(m, base, source, power, t_on, t):
    """`base` plus a rectangular heat pulse in one source; t is an array of times from the start of the pulse."""
    on = m.response(source, t)
    off = m.response(source, np.maximum(t - t_on, 0.0))
    return Obs({k: base[k][None, :] + power * (on[k] - np.where((t > t_on)[:, None], off[k], 0.0)) for k in base})


T_SCAN = np.unique(np.concatenate([np.linspace(0.0, 2.0, 201), np.geomspace(2.0, 300.0, 160)]))

# ====================================================================================================== A, B: stuck transmitter
rec.say("A, B transmitter stuck at the bound of the peak power")
def stuck(m, base, p0, p_peak, energy, keep_normal=False):
    """Face and wire peak after the transmitter was held at p_peak for the given energy.  The trip removes all RF power, which is also how
    S09 computed its case; keep_normal leaves the normal power on afterwards (a cut by the gate limit alone, the sequence going on)."""
    t_on = energy / p_peak
    o = pulse(m, base, "coil", p_peak - p0, t_on, T_SCAN)
    face, wire = o["face"], o["coil"]
    if not keep_normal:
        cool = m.response("coil", np.maximum(T_SCAN - t_on, 0.0))
        off = (T_SCAN > t_on)[:, None]
        face, wire = face - np.where(off, p0 * cool["face"], 0.0), wire - np.where(off, p0 * cool["coil"], 0.0)
    return float(face.max()), float(wire.max()), float(T_SCAN[np.argmax(face.max(axis=1))])


def energy_for(m, base, p0, p_peak, level, **kw):
    lo, hi = 1.0, 400.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if stuck(m, base, p0, p_peak, mid, **kw)[0] < level else (lo, mid)
    return 0.5 * (lo + hi)


out_tx = {}
E_NOW, T_NOW = b["safe_stuck_transmitter_energy_max_J"], b["safe_stuck_transmitter_time_max_s"]
for name, m in list(fine.items()) + list(models.items()):
    row = {}
    for start in (T_TRIP_HI, T_NORMAL):
        p0, base = start_state(m, start)
        sub = dict(rf_power_of_the_start_state_W=p0)
        for p_peak in (P_PEAK_MAX, P_PEAK_MIN):
            e43 = energy_for(m, base, p0, p_peak, T_NEVER)
            keys = ("face_peak_C", "wire_peak_C", "time_of_the_face_peak_s")
            sub[f"{p_peak:g} W"] = dict(energy_that_keeps_43C_J=e43, time_for_it_s=e43 / p_peak,
                                        by_energy={f"{e:g} J": dict(zip(keys, stuck(m, base, p0, p_peak, e))) for e in (10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0)},
                                        after_the_time_limit_of_the_basis=dict(zip(keys, stuck(m, base, p0, p_peak, T_NOW * p_peak)), energy_J=T_NOW * p_peak))
        row[f"start: face at {start:.1f} C"] = sub
    out_tx[name] = row
    r_ = row[f"start: face at {T_TRIP_HI:.1f} C"][f"{P_PEAK_MAX:g} W"]
    rec.say(f"  {name}: 43 C kept up to {r_['energy_that_keeps_43C_J']:.0f} J at {P_PEAK_MAX:g} W; 20 J leave {r_['by_energy']['20 J']['face_peak_C']:.2f} C, "
            f"{E_NOW:g} J {r_['by_energy'][f'{E_NOW:g} J']['face_peak_C']:.2f} C; {T_NOW} s at {P_PEAK_MAX:g} W leave {r_['after_the_time_limit_of_the_basis']['face_peak_C']:.2f} C")
rec.output("stuck_transmitter", out_tx)
if m09 is not None:
    s9 = S09_REF["transmitter_stuck_at_100_W_from_a_face_at_41_C"]
    p9, base9 = start_state(m09, T_NORMAL)
    rec.validate("stuck transmitter at 100 W from a face at 41 C, head of the first issue on the study grid of S09: face after 30 J (C)",
                 stuck(m09, base9, p9, P_PEAK_MIN, 30.0)[0], s9["face_after_30_J_C"], 0.05, "record of S09 (all RF removed after the pulse, as here)", relative=False)
    rec.validate("the same: longest stuck pulse that keeps 43 C (J)", energy_for(m09, base9, p9, P_PEAK_MIN, T_NEVER), s9["energy_that_keeps_43C_J"], 0.03,
                 "record of S09")
    kept = stuck(m09, base9, p9, P_PEAK_MIN, 30.0, keep_normal=True)[0] - stuck(m09, base9, p9, P_PEAK_MIN, 30.0)[0]
    rec.output("stuck_transmitter_if_the_sequence_goes_on_after_the_cut", dict(face_peak_higher_by_K=kept, note="cut by the gate limit alone, normal RF power "
               "continuing afterwards, against a cut that removes all RF power; first issue, hollow front, 30 J at 100 W"))
    rec.output("stuck_transmitter_grid_effect", dict(
        energy_that_keeps_43C_J={"0.5 grid": out_tx[REF][f"start: face at {T_TRIP_HI:.1f} C"][f"{P_PEAK_MAX:g} W"]["energy_that_keeps_43C_J"],
                                 "0.75 grid": out_tx[REF_FINE][f"start: face at {T_TRIP_HI:.1f} C"][f"{P_PEAK_MAX:g} W"]["energy_that_keeps_43C_J"]},
        note="the coarser grid lets the heat of a short pulse reach the face too early and errs to the safe side"))

# ====================================================================================================== C: gradient channel at its peak limit
rec.say("C gradient channel held at its peak limit")
out_gp = {}
m = models[REF]
p0, base = start_state(m, T_TRIP_HI)
for ch in ("Gx", "Gy"):
    power = I_PEAK**2 * R_GRAD[ch] - 0.5 * P_BOARD
    rows = {}
    for t_on in (0.1, b["grad_trip_time_max_s"], 1.0, 2.0, 5.0):
        o = pulse(m, base, f"{ch} tracks", power, t_on, T_SCAN)
        rows[f"cut after {t_on:g} s"] = dict(face_peak_C=float(fmax(o).max()), board_peak_C=float(o["board"].max()), energy_J=power * t_on,
                                              time_of_the_face_peak_s=float(T_SCAN[np.argmax(fmax(o))]))
    o = pulse(m, base, f"{ch} tracks", power, 1e9, T_SCAN)
    f_ = fmax(o)
    rows["not cut"] = dict(face_43C_after_s=float(np.interp(T_NEVER, f_, T_SCAN)) if f_.max() > T_NEVER else None,
                           board_100C_after_s=float(np.interp(100.0, o["board"][:, 0], T_SCAN)) if o["board"].max() > 100.0 else None)
    out_gp[f"{ch} at {I_PEAK:g} A ({I_PEAK**2 * R_GRAD[ch]:.0f} W)"] = rows
    r_ = rows[f"cut after {b['grad_trip_time_max_s']:g} s"]
    rec.say(f"  {ch}: cut after {b['grad_trip_time_max_s']:g} s: face {r_['face_peak_C']:.2f} C, board {r_['board_peak_C']:.0f} C; not cut: 43 C after {rows['not cut']['face_43C_after_s']:.1f} s")
rec.output("gradient_channel_at_the_peak_limit", out_gp)
if m09 is not None:
    p9, base9 = start_state(m09, T_NORMAL)
    o = pulse(m09, base9, "Gx tracks", I_PEAK**2 * R_GRAD["Gx"], 1e9, T_SCAN)
    rec.validate("Gx held at 10 A from a face at 41 C, head of the first issue: time to 43 C at the face (s)", float(np.interp(T_NEVER, fmax(o), T_SCAN)),
                 S09_REF["gx_at_10_A_from_a_face_at_41_C_face_43C_after_s"], 0.12, "record of S09 (study grid)")

# ====================================================================================================== D: r.m.s. limit without the face trip
rec.say("D both channels at the r.m.s. limit without end, face trip taken as failed")


def rms_for(m, base_face, level, channels):
    """r.m.s. current per channel at which the steady face reaches `level` on top of the state base_face."""
    unit = sum(R_GRAD[ch] * m.st[f"{ch} tracks"]["face"] for ch in channels)
    lo, hi = 0.0, 5.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if (base_face + mid * mid * unit).max() < level else (lo, mid)
    return 0.5 * (lo + hi)


out_rms = {}
for name, m in models.items():
    row = {}
    for label, p_rf in (("on top of a face at the normal-use limit (41 C)", None), ("on top of the RF limit of 1.0 W", P_RF), ("on top of the long-session RF limit", P_RF_LONG),
                        ("on top of the hottest protocol of the basis at 0.75 W", 0.75)):
        if p_rf is None:
            p_rf = m.rf_for_face(T_NORMAL)
        base = m.normal(p_rf, p_board=0.0)                                # the board heat is the gradient current itself
        sub = dict(rf_power_W=p_rf, face_without_gradients_C=float(base["face"].max()))
        for chs, cl in ((("Gx", "Gy"), "both channels"), (("Gx",), "Gx alone"), (("Gy",), "Gy alone")):
            sub[f"rms_current_for_43C_{cl.replace(' ', '_')}_A"] = rms_for(m, base["face"], T_NEVER, chs) if base["face"].max() < T_NEVER else 0.0
        for i_lim in (0.3, 0.4, 0.5, 1.0):
            face = base["face"] + i_lim**2 * sum(R_GRAD[ch] * m.st[f"{ch} tracks"]["face"] for ch in ("Gx", "Gy"))
            sub[f"steady_face_with_both_at_{i_lim:g}_A_C"] = float(face.max())
        row[label] = sub
    out_rms[name] = row
    r_ = row["on top of a face at the normal-use limit (41 C)"]
    rec.say(f"  {name}: 43 C is kept up to {r_['rms_current_for_43C_both_channels_A']:.2f} A r.m.s. in both channels ({r_['rms_current_for_43C_Gx_alone_A']:.2f} Gx alone, "
            f"{r_['rms_current_for_43C_Gy_alone_A']:.2f} Gy alone); 1.0 A gives {r_['steady_face_with_both_at_1_A_C']:.1f} C, 0.4 A {r_['steady_face_with_both_at_0.4_A_C']:.2f} C")
rec.output("rms_limit_without_the_face_trip", out_rms)
rec.output("gradient_normal_use", dict(rms_A=b["grad_rms_current_normal_use_model_A"], power_W=b["grad_rms_current_normal_use_model_A"] ** 2 * sum(R_GRAD.values()),
                                       longest_time_at_the_peak_limit_inside_one_window_s={f"{i:g} A": (i / I_PEAK) ** 2 * b["grad_rms_window_s"] for i in (0.4, 0.5, 1.0)},
                                       pulses_of_the_operating_current_per_second={f"{i:g} A": (i / b["grad_current_operating_max_A"]) ** 2 / b["grad_pulse_length_s"] for i in (0.2079, 0.4, 0.5, 1.0)}))

# ====================================================================================================== E: with the face trip working
rec.say("E the same commands with the face trip working")
out_trip, out_sens = {}, {}
T_LONG = np.unique(np.concatenate([np.linspace(0.0, 60.0, 121), np.geomspace(60.0, LAD[-1][0], 200)]))
T_AFTER = np.unique(np.concatenate([np.linspace(0.0, 60.0, 121), np.geomspace(60.0, 600.0, 40)]))
for name, m in models.items():
    row = {}
    p_n = min(P_RF, m.rf_for_face(T_NORMAL))                              # normal operation: the RF limit, or the power that puts the face at 41 C if that is lower
    rn = m.normal(p_n, p_board=0.0)
    out_sens[name] = dict(
        normal_operation=dict(rf_power_W=p_n, face_C=float(rn["face"].max()), sensors_minus_face_K={s_: float(rn["sens"][k] - rn["face"].max()) for k, s_ in enumerate(SENSORS)}),
        sensor_rise_over_face_rise={src: {s_: float(m.st[src]["sens"][k] / m.st[src]["face"].max()) for k, s_ in enumerate(SENSORS)} for src in SOURCES})
    commands = {f"both channels at {i:g} A r.m.s.": {f"{ch} tracks": i * i * R_GRAD[ch] for ch in ("Gx", "Gy")} for i in (0.4, 0.5, 1.0)}
    commands[f"Gy held at {I_PEAK:g} A, r.m.s. trip taken as failed"] = {"Gy tracks": I_PEAK**2 * R_GRAD["Gy"]}
    commands[f"transmitter at {P_PEAK_MAX:g} W, stuck-transmitter trip taken as failed"] = {"coil": P_PEAK_MAX - p_n}
    for label, pw in commands.items():
        on = {s_: m.response(s_, T_LONG) for s_ in pw}
        face = rn["face"][None, :] + sum(pw[s_] * on[s_]["face"] for s_ in pw)
        sens = rn["sens"][None, :] + sum(pw[s_] * on[s_]["sens"] for s_ in pw)
        sub = {}
        for k_s, s_name in enumerate(SENSORS[:2]):
            if sens[:, k_s].max() < T_TRIP_HI:
                sub[s_name] = dict(trips=False, face_at_the_end_C=float(face[-1].max()), sensor_at_the_end_C=float(sens[-1, k_s]))
                continue
            t_trip = float(np.interp(T_TRIP_HI, sens[:, k_s], T_LONG))
            ta = t_trip + T_AFTER
            f_after = rn["face"][None, :] - p_n * m.response("coil", T_AFTER)["face"]              # the trip removes the normal RF power as well
            for s_ in pw:
                f_after = f_after + pw[s_] * (m.response(s_, ta)["face"] - m.response(s_, T_AFTER)["face"])
            f_before = float(np.interp(t_trip, T_LONG, face.max(axis=1)))
            sub[s_name] = dict(trips=True, trip_after_s=t_trip, face_at_the_trip_C=f_before, face_peak_C=float(max(f_before, f_after.max())),
                               face_peak_after_the_trip_s=float(T_AFTER[np.argmax(f_after.max(axis=1))]))
        row[label] = sub
    out_trip[name] = row
    r_ = row["both channels at 1 A r.m.s."][SENSORS[0]]
    rec.say(f"  {name}: sensor in the wire plane reads {out_sens[name]['normal_operation']['sensors_minus_face_K'][SENSORS[0]]:+.2f} K against the face in normal operation; "
            f"both channels at 1.0 A: " + (f"trip after {r_['trip_after_s']:.0f} s, face peak {r_['face_peak_C']:.2f} C" if r_["trips"] else "no trip"))
rec.output("with_the_face_trip", out_trip)
rec.output("sensors", out_sens)

# ====================================================================================================== G: the front of the other part of update 2
out_env = {}
if not QUICK:
    rec.say("G the limits on the front of the other part of update 2")
    import head as head09                                                 # the module of S09: its solver class gets the added layers

    env_dir, env_src = cm.envelope_part("s1_front", ("envhead.py", "results.json"))
    rec.source("other part of update 2, simulation s1_front (added layers, materials, reference values)", env_src)
    envhead = cm.load_module("envhead", env_dir / "envhead.py")
    envhead.install(fv, head09)
    R_ENV = json.loads((env_dir / "results.json").read_text(encoding="utf-8"))
    IN_ENV = {i["name"]: i["value"] for i in R_ENV["inputs"]}
    env_in = lambda start: next(v for k_, v in IN_ENV.items() if k_.startswith(start))                         # noqa: E731
    MAT_ENV, STACK_ENV, EMIS_ENV = env_in("added materials"), env_in("chosen stack"), env_in("emissivities")[0]
    COMPACT, SQUARE, SHEET = tuple(env_in("compact housing outline")), env_in("half edge of the stock"), env_in("ceramic sheet thickness")
    SKIN = b["head_cassette_skin_m"]
    T_ROOM_MAX = env_in("highest room temperature")
    H_BLACK = 4 * 5.670374419e-8 * 305.0**3                               # radiation of the bay at 305 K, as there
    rec.input("front of the other part of update 2: stack, sheet, housing, emissivities", dict(stack_m=STACK_ENV, sheet_m=SHEET, sheet_half_edge_m=SQUARE, housing_m=COMPACT,
                                                                                               emissivity=EMIS_ENV, highest_room_C=T_ROOM_MAX),
              "record of studies/design_basis/update_2/envelope/s1_front (its chosen candidate)")

    def env_model(clearance_in_front_of_the_cassette_skin):
        """Head with the chosen front of the other part.  The clearance between gradient board and cassette skin is air; it lies in front of the
        cassette skin (0.3 mm) that covers the magnet.  The other part's own model puts the layer behind the front of that skin, where only 0.1 mm of
        it meets the board region of S09; that placement is kept as one case, because its record is the check of this driver."""
        s = dataclasses.replace(spec(b), housing=COMPACT, cover=STACK_ENV["cover"], wire_centre=STACK_ENV["wire_centre"], shield_behind_coil=STACK_ENV["shield_behind_coil"],
                                front="hollow", bay="radiating", emissivity=EMIS_ENV, radiation_h_black=H_BLACK)
        zc, zs1 = -s.cover, -(s.wire_centre + 0.5 * s.wire_diameter + STACK_ENV["bond"])
        zf, zmag = -(s.wire_centre + s.shield_behind_coil), -s.face_to_skin
        ztray = -(s.face_to_skin + s.cube + s.tray_wall)
        tray = (0.5 * s.n_along * s.pitch + s.tray_wall, 0.5 * s.n_across * s.pitch + s.tray_wall)
        z_skin = zmag + SKIN
        gap = (z_skin, z_skin + STACK_ENV["gap"]) if clearance_in_front_of_the_cassette_skin else (z_skin - STACK_ENV["gap"], z_skin)
        lay = lambda name, mat, z0, z1, only, **where: dict(z0=z0, z1=z1, name=name, k=MAT_ENV[mat]["k"], cap=MAT_ENV[mat]["cap"], only=only, **where)      # noqa: E731
        layers = [dict(z0=gap[0], z1=gap[1], name="cassette gap", k=0.026, cap=1.2e3, half=(1.0, 1.0), only=("board",)),
                  lay("compound skin", "compound", zs1, zc, ("bay",), half=(1.0, 1.0)), lay("foam", "foam", zf, zs1, ("bay",), half=(1.0, 1.0)),
                  lay("sheet", "aluminium nitride", zs1 - SHEET, zs1, ("bay", "front", "former", "foam"), half=(SQUARE, SQUARE)),
                  lay("end stop", "elastomer", ztray, zmag, ("bay",), pole=tray), lay("side stop", "elastomer", ztray, zmag, ("bay",), side=tray)]
        h = envhead.build(head09, s, layers)
        g = h.g
        area = 4 * float(np.sum(g.vol[g.where("cassette gap")])) / (s.board_outline[0] * s.board_outline[1])
        if clearance_in_front_of_the_cassette_skin:                       # the tracks and the board heat lie in the laminate, not in the air behind it
            for n_ in ("board, even", "Gx tracks", "Gy tracks"):
                w_ = g.sources[n_] * np.broadcast_to(g.Z > gap[1], g.shape)
                g.sources[n_] = w_ / w_.sum()
                g.rhs[n_] = g.sources[n_][g.live] / g.symmetry
        m_ = Model(b, built=(s, h))
        m_.steady(["blood", "room", "coil", "front-end", "board, even", "Gx tracks", "Gy tracks"])
        return m_, area

    ref_env = R_ENV["outputs"]["candidates"][R_ENV["outputs"]["chosen"]]
    for label, flag in (("clearance as the model of the other part places it", False), ("clearance in front of the cassette skin, as the stack is drawn", True)):
        m, thick = env_model(flag)
        if not flag:
            rec.validate("head with the front of the other part, driven here on the 0.5 grid: face at 1.0 W of RF and 0.8 W outside the coil (C)", float(fmax(m.normal(1.0))),
                         ref_env["face_at_1.0W_rf_and_0.8W_other_C"], 0.25, "record of the other part, grid 0.75", relative=False)
            rec.validate("the same: rise per watt in the wire (K/W)", float(m.st["coil"]["face"].max()), ref_env["rise_K_per_W_in_the_wire"], 0.03, "record of the other part, grid 0.75")
        row = dict(thickness_of_the_air_layer_as_painted_m=thick, face_at_the_rf_limit_C={f"room {t_:g} C": float(fmax(m.normal(P_RF, t_room=t_))) for t_ in (T_ROOM, T_ROOM_MAX)},
                   rf_power_that_holds_41C_W={f"room {t_:g} C": m.rf_for_face(T_NORMAL, t_room=t_) for t_ in (T_ROOM, T_ROOM_MAX)},
                   trip_sensor_at_the_rf_limit_C={f"room {t_:g} C": float(m.normal(P_RF, t_room=t_)["sens"][0]) for t_ in (T_ROOM, T_ROOM_MAX)},
                   trip_sensor_rise_over_face_rise_for_heat_in_the_wire=float(m.st["coil"]["sens"][0] / m.st["coil"]["face"].max()))
        lim_ = {}
        for state, p_rf, t_ in (("on top of the RF limit, room 25 C", P_RF, T_ROOM), ("on top of the RF limit, room 30 C", P_RF, T_ROOM_MAX),
                                ("on top of a face at 41 C", None, T_ROOM)):
            p_ = m.rf_for_face(T_NORMAL, t_room=t_) if p_rf is None else p_rf
            base = m.normal(p_, p_board=0.0, t_room=t_)
            sub = dict(rf_power_W=p_, face_without_gradients_C=float(fmax(base)))
            for chs, cl in ((("Gx", "Gy"), "both_channels"), (("Gy",), "Gy_alone")):
                sub[f"rms_current_for_43C_{cl}_A"] = rms_for(m, base["face"], T_NEVER, chs)
            for i_ in (0.4, 0.5, 1.0):
                sub[f"steady_face_with_both_at_{i_:g}_A_C"] = float((base["face"] + i_**2 * sum(R_GRAD[ch] * m.st[f"{ch} tracks"]["face"] for ch in ("Gx", "Gy"))).max())
            lim_[state] = sub
        row["rms_limit_without_the_face_trip"] = lim_
        if flag:
            m.march(ladder(0.01, 120.0), ["coil", "Gy tracks"])
            p0, base = start_state(m, T_TRIP_HI)
            tx_ = {f"{e:g} J": stuck(m, base, p0, P_PEAK_MAX, e)[0] for e in (20.0, 30.0)}
            row["stuck_transmitter_from_a_face_at_41p5_C"] = dict(power_W=P_PEAK_MAX, face_peak_C=tx_, energy_that_keeps_43C_J=energy_for(m, base, p0, P_PEAK_MAX, T_NEVER))
            t_ = np.unique(np.concatenate([np.linspace(0.0, 0.2, 201), np.linspace(0.2, 60.0, 600)]))
            hot = m.normal(P_RF)                                          # normal operation at the RF limit in a 25 C room
            act = {}
            for lab_, src, pw in ((f"transmitter at {P_PEAK_MAX:g} W", "coil", P_PEAK_MAX - P_RF), (f"Gy held at {I_PEAK:g} A", "Gy tracks", I_PEAK**2 * R_GRAD["Gy"])):
                on = m.response(src, t_)
                sens = hot["sens"][0] + pw * on["sens"][:, 0]
                face = (hot["face"][None, :] + pw * on["face"]).max(axis=1)
                t_trip = float(np.interp(T_TRIP_HI, sens, t_)) if sens.max() > T_TRIP_HI else None
                act[lab_] = dict(face_trip_after_s=t_trip, face_at_the_trip_C=None if t_trip is None else float(np.interp(t_trip, t_, face)))
            row["face_trip"] = act
        out_env[label] = row
        rec.say(f"  {label}: air layer {thick * 1e3:.3f} mm; face at 1.0 W {row['face_at_the_rf_limit_C']['room 25 C']:.2f} C, 41 C at {row['rf_power_that_holds_41C_W']['room 25 C']:.2f} W; "
                f"sensor {row['trip_sensor_at_the_rf_limit_C']['room 25 C']:.2f} / {row['trip_sensor_at_the_rf_limit_C']['room 30 C']:.2f} C (room 25 / 30 C); "
                f"43 C kept up to {lim_['on top of a face at 41 C']['rms_current_for_43C_both_channels_A']:.2f} A in both channels on a face at 41 C, "
                f"{lim_['on top of the RF limit, room 30 C']['rms_current_for_43C_both_channels_A']:.2f} A on the RF limit in a 30 C room")
    rec.output("front_of_the_other_part_of_update_2", out_env)

# ====================================================================================================== summary for the decisions
ref_tx = out_tx[REF_FINE if REF_FINE in out_tx else REF][f"start: face at {T_TRIP_HI:.1f} C"]
ref_rms = out_rms[REF]["on top of a face at the normal-use limit (41 C)"]
rec.output("summary", dict(
    head=REF, start_of_the_faults_face_C=T_TRIP_HI,
    stuck_transmitter_energy_that_keeps_43C_J={k: v["energy_that_keeps_43C_J"] for k, v in ref_tx.items() if k.endswith(" W")},
    face_after_20_J_C={k: v["by_energy"]["20 J"]["face_peak_C"] for k, v in ref_tx.items() if k.endswith(" W")},
    face_after_30_J_C={k: v["by_energy"]["30 J"]["face_peak_C"] for k, v in ref_tx.items() if k.endswith(" W")},
    face_after_the_time_limit_of_the_basis_C={k: v["after_the_time_limit_of_the_basis"]["face_peak_C"] for k, v in ref_tx.items() if k.endswith(" W")},
    face_peak_with_the_face_trip_working_C={label: (sub_[SENSORS[0]]["face_peak_C"] if sub_[SENSORS[0]]["trips"] else sub_[SENSORS[0]]["face_at_the_end_C"])
                                            for label, sub_ in out_trip[REF].items()},
    seconds_to_the_face_trip={label: (sub_[SENSORS[0]]["trip_after_s"] if sub_[SENSORS[0]]["trips"] else None) for label, sub_ in out_trip[REF].items()},
    gradient_at_the_peak_limit_cut_after_the_trip_time_face_C={k: v[f"cut after {b['grad_trip_time_max_s']:g} s"]["face_peak_C"] for k, v in out_gp.items()},
    rms_current_that_keeps_43C_without_the_face_trip_A=dict(both=ref_rms["rms_current_for_43C_both_channels_A"], gx=ref_rms["rms_current_for_43C_Gx_alone_A"], gy=ref_rms["rms_current_for_43C_Gy_alone_A"]),
    steady_face_with_both_channels_at_the_limit_C={f"{i:g} A": ref_rms[f"steady_face_with_both_at_{i:g}_A_C"] for i in (0.3, 0.4, 0.5, 1.0)},
    over_the_fronts_rms_current_for_43C_both_A={n: v["on top of a face at the normal-use limit (41 C)"]["rms_current_for_43C_both_channels_A"] for n, v in out_rms.items()}))

# ====================================================================================================== figure
if not QUICK and not rec.check:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
    tt = np.unique(np.concatenate([np.linspace(0.0, 3.0, 301), np.geomspace(3.0, 110.0, 100)]))
    m = fine.get(REF_FINE, models[REF])
    p0, base = start_state(m, T_TRIP_HI)
    for e_, colr in ((20.0, "tab:green"), (30.0, "tab:blue"), (50.0, "tab:orange"), (80.0, "tab:red")):
        o = pulse(m, base, "coil", P_PEAK_MAX - p0, e_ / P_PEAK_MAX, tt)
        cool = m.response("coil", np.maximum(tt - e_ / P_PEAK_MAX, 0.0))
        axs[0].semilogx(np.maximum(tt, 1e-3), (o["face"] - np.where((tt > e_ / P_PEAK_MAX)[:, None], p0 * cool["face"], 0.0)).max(axis=1), color=colr, label=f"{e_:g} J at {P_PEAK_MAX:g} W")
    m = models[REF]
    p0, base = start_state(m, T_TRIP_HI)
    for ch, colr in (("Gx", "tab:purple"), ("Gy", "tab:brown")):
        o = pulse(m, base, f"{ch} tracks", I_PEAK**2 * R_GRAD[ch], b["grad_trip_time_max_s"], tt)
        axs[0].semilogx(np.maximum(tt, 1e-3), fmax(o), "--", color=colr, label=f"{ch} at {I_PEAK:g} A for {b['grad_trip_time_max_s']:g} s")
    axs[0].axhline(T_NEVER, color="k", lw=0.8)
    axs[0].set_xlabel("time after the start of the fault (s)")
    axs[0].set_ylabel("hottest point of the face (C)")
    axs[0].set_title("faults from a face at 41.5 C")
    axs[0].legend(fontsize=7)
    cur = np.linspace(0.0, 1.0, 51)
    for (name, mm_), colr in zip(models.items(), ("tab:blue", "tab:orange", "tab:red")):
        base = mm_.normal(mm_.rf_for_face(T_NORMAL), p_board=0.0)
        unit = sum(R_GRAD[ch] * mm_.st[f"{ch} tracks"]["face"] for ch in ("Gx", "Gy"))
        axs[1].plot(cur, [(base["face"] + c * c * unit).max() for c in cur], color=colr, label=name.split(":")[-1].strip()[:44])
    axs[1].axhline(T_NEVER, color="k", lw=0.8)
    axs[1].axvline(b["grad_rms_current_normal_use_model_A"], color="0.5", lw=0.8, ls=":")
    axs[1].set_xlabel("r.m.s. current in both gradient channels, without end (A)")
    axs[1].set_ylabel("steady face, head already at 41 C, no face trip (C)")
    axs[1].legend(fontsize=7)
    labels, vals = [], []
    for label, sub in out_trip[REF].items():
        r_ = sub[SENSORS[0]]
        labels.append(label.replace(", r.m.s. trip taken as failed", "*").replace(", stuck-transmitter trip taken as failed", "*"))
        vals.append(r_["face_peak_C"] if r_["trips"] else r_["face_at_the_end_C"])
    axs[2].barh(np.arange(len(vals)), vals, color="tab:blue")
    axs[2].axvline(T_NEVER, color="k", lw=0.8)
    axs[2].set_xlim(40.5, max(44.0, max(vals) + 0.3))
    axs[2].set_yticks(np.arange(len(vals)))
    axs[2].set_yticklabels(labels, fontsize=7)
    axs[2].invert_yaxis()
    axs[2].set_xlabel("face peak with the face trip working, sensor in the wire plane (C)")
    for ax in axs:
        ax.grid(alpha=0.3)
    cm.save_figure(fig, HERE / "fig_trips.png")
    rec.figure("fig_trips.png")
    plt.close(fig)
elif not QUICK:
    rec.d["figures"] = ["fig_trips.png"]

sys.exit(rec.write())
