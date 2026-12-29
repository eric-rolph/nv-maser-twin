"""S01 - the plate magnet of the head as built.

What is modelled
  V  solver checks: cuboid field against magpylib and a closed form, a permeable sphere against its
     closed form, convergence with the subdivision, the rigid plate against the design-basis table;
     checks of the result code: the sampler against the limits of the requirement, slice warp and
     tilt of a plate with a known tilt, the knee allowance, the error budget against closed forms
  A  nominal plate with the recoil permeability of sintered NdFeB (moment method, cubes subdivided,
     magnetisation solved): field, gradient, Larmor frequency on the axis, 3D frequency map, off-axis
     shifts, dipole moment, demagnetising field against the knee at 35 C
  B  sensitivities: joints, face distance, temperature (uniform and gradients across the plate)
  C  Monte Carlo over cube moment, direction, size, position, joints and face distance for the two
     cube classes of REQ-PLT-008 (as bought, sorted), with and without the placement rule: field,
     gradient, slice warp at 10 mm, yields; other readings of the tolerances beside them
  D  reconstruction input: frequency map (frequency_map.csv) and the error left when the nominal map
     is used for an as-built plate; slice purity of nominal and as-built plates
  E  the same nominal table for the cassettes with 7 and 6 cubes along B0

Run:   python studies/validation/S01_plate_as_built/run.py            (about an hour with 4 processes: on the Colab machine or through the queue)
       python studies/validation/S01_plate_as_built/run.py --quick    (under a minute, 12 plates per class)
Writes results.json, frequency_map.csv and four figures next to this file.
"""
from __future__ import annotations

import importlib.util
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from pathlib import Path

_CHILD = mp.current_process().name != "MainProcess"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1" if _CHILD else os.environ.get(_v, "4")

import numpy as np  # noqa: E402
from scipy.special import ndtr, ndtri  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import platelib as pl  # noqa: E402
from vp import ROOT, Record, basis  # noqa: E402

mm = 1e-3
SEED = 20261229
WORKERS = 4
B = basis()
EDGE, JOINT, JOINT_MAX, FACE = B["plate_cube_edge_m"], B["plate_joint_nominal_m"], B["plate_joint_max_m"], B["plate_face_to_skin_m"]
NX, NY, BR = B["plate_cubes_along_b0_count"], B["plate_cubes_across_count"], B["plate_remanence_T"]
BR_MAX = B["plate_remanence_range_T"][1]
DEPTHS = np.array(B["plate_depth_m"])
GAMMA = B["const_proton_gamma_Hz_per_T"]
# data-sheet values (not in the design basis), recorded as inputs in main()
CHI_PAR, CHI_PERP = 0.05, 0.15
HCJ_MIN_20C, ALPHA_HCJ, H_ALLOWANCE = 875e3, -0.0062, 150e3
T_REF, T_USE = 20.0, 35.0
MEASURE_DIRECTION = math.radians(0.2)      # accuracy of the direction measurement that the placement rule is run with
PIMG = ROOT / "studies" / "design_basis" / "imaging"
# requirement lines that are not met and that waivers.json is about (see platelib.waiver_guard)
WAIVED_LINES = {"REQ-PLT-003": ["B0 loss when every joint is at the 0.10 mm maximum"],
                "REQ-PLT-005": ["as built, cubes as bought: largest B0 deviation"],
                "REQ-PLT-007": ["as built, cubes as bought: largest gradient deviation", "as built, sorted cubes: largest gradient deviation",
                                "simulated fix: sorted cubes"]}


# ---------------------------------------------------------------------------------------------- as-built plates
def cube_limits():
    """The six numbers of REQ-PLT-008: moment (%), direction (degrees), size (mm) as bought, then the same sorted."""
    num = [float(x) for x in re.findall(r"\+-\s*([0-9.]+)", B["requirements"]["REQ-PLT-008"]["value"])]
    assert len(num) == 6, num
    return num


def tolerance_classes():
    """Cube classes of REQ-PLT-008 and the face tolerance of REQ-PLT-004, read from the requirement texts."""
    num = cube_limits()
    face = float(re.findall(r"\+-\s*([0-9.]+)", B["requirements"]["REQ-PLT-004"]["tolerance"])[0]) * mm
    # every cube is measured and accepted to the moment limit 'as bought' (first number of the requirement), in both classes
    common = dict(face=face, jig=0.05 * mm, flat=0.02 * mm, br_lo=B["plate_remanence_range_T"][0], br_hi=B["plate_remanence_range_T"][1],
                  moment_accept=num[0] / 100, place=False, measure_angle=0.0, sigma=False)
    bought = dict(common, moment_within=0.010, angle=math.radians(num[1]), size=num[2] * mm)
    srt = dict(common, moment_within=num[3] / 100, angle=math.radians(num[4]), size=num[5] * mm)
    # the fix that is simulated: the same cubes, those with the smallest measured deviations placed nearest to the axis;
    # the direction is measured with an error of its own
    return {"as bought": bought, "sorted": srt, "as bought, placed by measurement": dict(bought, place=True, measure_angle=MEASURE_DIRECTION),
            "sorted, placed by measurement": dict(srt, place=True, measure_angle=MEASURE_DIRECTION)}


def variant_classes():
    """Other readings and assumptions, run beside the main classes with fewer plates."""
    cl = tolerance_classes()
    bought, srt = cl["as bought"], cl["sorted"]
    return {"sorted, without the incoming acceptance": dict(srt, moment_accept=None),
            "sorted, placed, perfect measurement": dict(srt, place=True),
            "sorted, placed, direction measured to +-0.1 degree": dict(srt, place=True, measure_angle=math.radians(0.1)),
            # system study s9, the source of the text of REQ-PLT-008, used the same numbers as standard deviations
            "as bought, limits read as standard deviations": dict(bought, sigma=True, moment_within=bought["moment_accept"], moment_accept=None),
            "sorted, limits read as standard deviations": dict(srt, sigma=True, moment_accept=None)}


SOURCES = ("lot remanence", "cube moment", "cube direction", "cube size", "joints", "position in the jig", "face distance")


def source_classes():
    """The class 'as bought' with one error source at a time (for the error budget)."""
    base = tolerance_classes()["as bought"]
    return {s: dict(base, only=s) for s in SOURCES}


def moment_band(lot, cls):
    """Lowest and highest cube moment (over nominal) of a lot: the spread inside the lot, cut by the incoming acceptance."""
    lo, hi = lot * (1 - cls["moment_within"]), lot * (1 + cls["moment_within"])
    if cls["moment_accept"] is not None:      # cubes outside the acceptance band are rejected at incoming inspection
        lo, hi = np.maximum(lo, 1 - cls["moment_accept"]), np.minimum(hi, 1 + cls["moment_accept"])
    return lo, hi


def sample_plate(index: int, cls: dict):
    """One as-built plate: cube centres, half sizes, easy axes, remanent magnetisation (A/m).

    The same index gives the same underlying random numbers for both classes (paired comparison).
    """
    rng = np.random.default_rng([SEED, index])
    n = NX * NY
    u_lot, u_mom = rng.uniform(0, 1), rng.uniform(-1, 1, n)
    u_size, u_ang = rng.uniform(-1, 1, (n, 3)), rng.uniform(-1, 1, (n, 2))
    u_jx, u_jy = rng.uniform(0, 1, (NY, NX - 1)), rng.uniform(0, 1, NY - 1)
    u_pos, u_chain, u_face = rng.uniform(-1, 1, (n, 2)), rng.uniform(-1, 1, NY), rng.uniform(-1, 1)
    u_meas = rng.uniform(-1, 1, (n, 2))        # error of the direction measurement; drawn last, so the numbers above do not move
    only = cls.get("only")
    if only:                                   # all other sources at their nominal value
        z = lambda u, name, mid=0.0: u if only == name else np.full_like(u, mid)      # noqa: E731
        u_lot = u_lot if only == "lot remanence" else 0.5
        u_mom, u_ang, u_size = z(u_mom, "cube moment"), z(u_ang, "cube direction"), z(u_size, "cube size")
        u_jx, u_jy = z(u_jx, "joints"), z(u_jy, "joints")
        u_pos, u_chain = z(u_pos, "position in the jig"), z(u_chain, "position in the jig")
        u_face = u_face if only == "face distance" else 0.0
    if cls["sigma"]:                           # the limits are standard deviations of normal distributions
        u_mom, u_size, u_ang = (ndtri((u + 1) / 2) for u in (u_mom, u_size, u_ang))
    if cls["place"]:
        jj, ii = np.divmod(np.arange(n), NX)
        seats = np.argsort(np.hypot(ii - (NX - 1) / 2, jj - (NY - 1) / 2), kind="stable")
        perm = np.empty(n, int)
        # every cube is measured (REQ-PLT-008): rank by the measured direction error, moment against the set mean and size
        # error, weighted roughly as they act on the gradient at 5 mm (see the error budget); moment and size are taken
        # as measured exactly
        seen = u_ang + cls["measure_angle"] / cls["angle"] * u_meas
        score = np.sqrt(seen[:, 0] ** 2 + seen[:, 1] ** 2 + 0.5 * (u_mom - u_mom.mean()) ** 2 + 0.15 * (u_size**2).sum(axis=1))
        perm[seats] = np.argsort(score, kind="stable")
        u_mom, u_size, u_ang = u_mom[perm], u_size[perm], u_ang[perm]
    lot = (cls["br_lo"] + u_lot * (cls["br_hi"] - cls["br_lo"])) / BR
    if cls["sigma"]:
        mom = lot * (1 + cls["moment_within"] * u_mom)
    else:
        lo, hi = moment_band(lot, cls)
        mom = lo + (u_mom + 1) / 2 * (hi - lo)
    size = (EDGE + cls["size"] * u_size).reshape(NY, NX, 3)
    ang = cls["angle"] * u_ang
    e = np.column_stack([np.ones(n), ang[:, 0], ang[:, 1]])
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    jx = JOINT + u_jx * (JOINT_MAX - JOINT)
    jy = JOINT + u_jy * (JOINT_MAX - JOINT)
    c = np.zeros((NY, NX, 3))
    for j in range(NY):                       # chains of NX cubes bonded head to tail
        left = np.concatenate([[0.0], np.cumsum(size[j, :-1, 0] + jx[j])])
        x = left + size[j, :, 0] / 2
        c[j, :, 0] = x - (left[-1] + size[j, -1, 0]) / 2 + cls["jig"] * u_chain[j]
    width = size[:, :, 1].max(axis=1)         # chains pressed side by side: the widest cube sets the pitch
    lefty = np.concatenate([[0.0], np.cumsum(width[:-1] + jy)])
    c[:, :, 1] = (lefty + width / 2 - (lefty[-1] + width[-1]) / 2)[:, None] + (cls["flat"] * u_pos[:, 0]).reshape(NY, NX)
    top = -(FACE + cls["face"] * u_face) + (cls["flat"] * u_pos[:, 1]).reshape(NY, NX)
    c[:, :, 2] = top - size[:, :, 2] / 2
    size = size.reshape(n, 3)
    mr = mom * BR / pl.MU0 * EDGE**3 / np.prod(size, axis=1)       # the measured quantity is the moment
    return c.reshape(n, 3), size / 2, e, mr, dict(lot=lot, face=float(top.mean() + FACE))


def sampler_limits(cls, plates=20):
    """Largest deviations that the sampler gives a class over some plates (for the check against the requirement text)."""
    out = dict(angle_deg=0.0, size_m=0.0, moment=0.0, moment_spread_in_a_plate=0.0)
    for i in range(plates):
        _, h, e, mr, info = sample_plate(i, cls)
        mom = mr * pl.MU0 / BR * np.prod(2 * h, axis=1) / EDGE**3
        for key, val in (("angle_deg", np.degrees(np.arctan2(np.abs(e[:, 1:]), e[:, :1])).max()), ("size_m", np.abs(2 * h - EDGE).max()),
                         ("moment", np.abs(mom - 1).max()), ("moment_spread_in_a_plate", (mom.max() - mom.min()) / info["lot"])):
            out[key] = max(out[key], float(val))
    return out


def direction_sensitivity(c, h, step=5e-5):
    """Change of the gradient on the axis (T/m per radian) when one cube is turned towards y or z: (cubes, 2, depths).

    First order and rigid: turning a cube by a small angle adds its magnetisation times the angle across the easy axis,
    and on the axis only the component along B0 of that field changes |B|.
    """
    axis = np.zeros((2 * len(DEPTHS), 3))
    axis[:, 2] = np.concatenate([DEPTHS + step, DEPTHS - step])
    out = np.zeros((len(c), 2, len(DEPTHS)))
    for k in range(len(c)):
        for j, comp in enumerate((1, 2)):
            bx = pl.bfield(axis, pl.Cells(c[k:k + 1], h[k:k + 1], [np.eye(3)[comp]], [BR / pl.MU0]))[:, 0]
            out[k, j] = (bx[:len(DEPTHS)] - bx[len(DEPTHS):]) / (2 * step)
    return out


def lot_mean_moment(cls, n=200001):
    """Mean cube moment of a plate (over nominal) for lots spread evenly over the remanence band: n values."""
    lot = (cls["br_lo"] + (np.arange(n) + 0.5) / n * (cls["br_hi"] - cls["br_lo"])) / BR
    lo, hi = moment_band(lot, cls)
    return (lo + hi) / 2


def budget_yield(budget, cls, scale, bias, tol):
    """Share of plates inside +-tol of the B0 table at each depth, without the class Monte Carlo.

    The mean moment of a plate follows its lot in closed form; the other sources add a normal spread and a shift
    taken from the one-source runs (cubes as bought), scaled to the class by 'scale' (moment, direction, size).
    """
    bias, var = np.array(bias, float), np.zeros(len(DEPTHS))
    for src, k_mean, k_std in (("cube moment", scale[0], scale[0]), ("cube direction", scale[1] ** 2, scale[1]), ("cube size", scale[2], scale[2]),
                               ("joints", 1.0, 1.0), ("position in the jig", 1.0, 1.0), ("face distance", 1.0, 1.0)):
        bias = bias + k_mean * np.array(budget[src]["b0_mean_percent"]) / 100
        var = var + (k_std * np.array(budget[src]["b0_std_percent"]) / 100) ** 2
    m = lot_mean_moment(cls)[:, None]
    return (ndtr(((1 + tol) / m - 1 - bias) / np.sqrt(var)) - ndtr(((1 - tol) / m - 1 - bias) / np.sqrt(var))).mean(axis=0)


def knee_allowed(temperature_c):
    """Largest opposing field along the easy axis (A/m) that the data sheets allow at a magnet temperature."""
    return HCJ_MIN_20C * (1 + ALPHA_HCJ * (temperature_c - T_REF)) - H_ALLOWANCE


def knee_temperature(h_demag):
    """Magnet temperature (C) at which the demagnetising field h_demag (A/m) reaches the allowance."""
    return T_REF + ((h_demag + H_ALLOWANCE) / HCJ_MIN_20C - 1) / ALPHA_HCJ


def pole_face_points(cells):
    """Points 1 um inside the end pole face of the plate, at the centres of the faces of the end cells."""
    x_face = cells.c[:, 0] + cells.h[:, 0]
    end = np.isclose(x_face, x_face.max())
    return cells.c[end] + np.array([1.0, 0.0, 0.0]) * (cells.h[end, :1] - 1e-6)


def eval_points():
    """Axis points (value and gradient), the SNR window at 10 mm and the lateral field of view at 10 mm."""
    step = 5e-5
    axis = np.zeros((3 * len(DEPTHS), 3))
    axis[:, 2] = np.concatenate([DEPTHS, DEPTHS + step, DEPTHS - step])
    rw = B["perf_window_diameter_m"] / 2
    ring = [(0.0, 0.0)] + [(rw * f * math.cos(a), rw * f * math.sin(a)) for f, k in ((1 / 3, 6), (2 / 3, 12), (1.0, 18))
                           for a in np.arange(k) * 2 * math.pi / k]
    fx, fy = B["grad_lateral_field_of_view_m"][0] / 2, B["grad_lateral_field_of_view_m"][1] / 2
    fov = [(x, y) for x in np.linspace(-fx, fx, 7) for y in np.linspace(-fy, fy, 7)]
    z10 = DEPTHS[1]
    lat = np.array([(x, y, z10) for x, y in ring + fov])
    return axis, lat, len(ring), step


def plate_metrics(bfun, nominal: dict):
    """Field figures of one plate (its flux density as a function of the points) against the nominal reference."""
    axis, lat, n_ring, step = eval_points()
    ba = np.linalg.norm(bfun(axis), axis=1).reshape(3, -1)
    b0, g = ba[0], (ba[1] - ba[2]) / (2 * step)
    bl = np.linalg.norm(bfun(lat), axis=1)
    scale = float(np.sum(b0 * nominal["b0"]) / np.sum(nominal["b0"] ** 2))
    out = dict(b0=b0, g=g, scale=scale)
    for tag, ref in (("raw", nominal["lat"]), ("fit", scale * nominal["lat"])):
        dz = -(bl - ref) / nominal["gz_lat"]            # depth error of the frequency-selected slice
        out[f"dz_axis_{tag}"] = float(dz[0])
        out[f"dz_window_rms_{tag}"] = float(np.sqrt(np.mean(dz[:n_ring] ** 2)))
        out[f"dz_fov_max_{tag}"] = float(np.abs(dz[n_ring:]).max())
        out[f"df_fov_max_{tag}"] = float(np.abs(bl - ref)[n_ring:].max() * GAMMA)
    dzw = -(bl - nominal["lat"])[:n_ring] / nominal["gz_lat"][:n_ring]
    out["warp_window_rms"] = float(np.std(dzw))
    xy = lat[:n_ring, :2]
    coef = np.linalg.lstsq(np.column_stack([np.ones(n_ring), xy]), dzw, rcond=None)[0]
    out["tilt_deg"] = float(np.degrees(np.arctan(np.hypot(coef[1], coef[2]))))
    return out


def nominal_reference(n_sub: int):
    c, h, e, mr = pl.plate_cubes(NX, NY, EDGE, JOINT, FACE, BR)
    cells = pl.solve(pl.subdivide(c, h, e, mr, n_sub), CHI_PAR, CHI_PERP)
    axis, lat, n_ring, step = eval_points()
    ba = np.linalg.norm(pl.bfield(axis, cells), axis=1).reshape(3, -1)
    up, dn = lat.copy(), lat.copy()
    up[:, 2] += step
    dn[:, 2] -= step
    gz = (np.linalg.norm(pl.bfield(up, cells), axis=1) - np.linalg.norm(pl.bfield(dn, cells), axis=1)) / (2 * step)
    return dict(b0=ba[0], g=(ba[1] - ba[2]) / (2 * step), lat=np.linalg.norm(pl.bfield(lat, cells), axis=1), gz_lat=gz, cells=cells)


_NOM = {}


def mc_task(args):
    """Worker: plates i0..i1 of every class with the full permeable solve (2 x 2 x 2 cells per cube)."""
    i0, i1, group = args
    if "ref" not in _NOM:
        _NOM["ref"] = nominal_reference(2)
        _NOM["main"] = tolerance_classes()
        _NOM["sources"] = source_classes()
        _NOM["variants"] = variant_classes()
    rows = []
    for i in range(i0, i1):
        for name, cls in _NOM[group].items():
            c, h, e, mr, info = sample_plate(i, cls)
            cells = pl.solve(pl.subdivide(c, h, e, mr, 2), CHI_PAR, CHI_PERP)
            m = plate_metrics(lambda p, cc=cells: pl.bfield(p, cc), _NOM["ref"])
            rows.append(dict(index=i, cls=name, lot=info["lot"], face=info["face"],
                             **{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in m.items()}))
    return rows


# ---------------------------------------------------------------------------------------------- slice purity
def _slice_tools():
    """The slice-origin calculator of the imaging panel (read-only evidence code), loaded under its own name."""
    for p in (PIMG,):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import sslib as ss
    import stack as st
    spec = importlib.util.spec_from_file_location("s02b_purity_run", PIMG / "s02b_purity" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return ss, st, mod.slice_origin


def purity_task(args):
    """Slice purity at 10 mm of one plate given as cube-level cuboids (c, h, m); mirrored four times if not symmetric."""
    label, c, h, m, symmetric = args
    ss, st, slice_origin = _slice_tools()
    cubes = pl.Cells(c, h, [[1.0, 0, 0]], [0.0])
    cubes.m = np.asarray(m)
    tot = inw = 0.0
    hist = None
    for sx, sy in ((1, 1),) if symmetric else ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        sgn = np.array([sx, sy, 1.0])
        probe = ss.Probe(lambda p, s=sgn: pl.bfield(np.asarray(p) * s, cubes), st.spiral(st.UNIVERSAL_R_OUT), label)
        o = slice_origin(probe, float(DEPTHS[1]), B["rf_pulse_180_s"][1])
        tot += o["total_signal"]
        inw += o["in_window_signal"]
        hz = np.array(o["hist"]) * o["total_signal"]
        hist = hz if hist is None else hist + hz
        zc = np.array(o["hist_z_mm"])
    cum = np.cumsum(hist) / hist.sum()
    edges = zc + 0.125
    z10, z90 = float(np.interp(0.1, cum, edges)), float(np.interp(0.9, cum, edges))
    return dict(label=label, purity=float(inw / tot), z10_mm=z10, z90_mm=z90, extent_mm=z90 - z10)


def cube_level(cells):
    """Cube-level stand-in of a solved plate: every cube with the mean magnetisation of its cells."""
    ids = np.unique(cells.owner)
    vol = cells.volume
    c = np.array([cells.c[cells.owner == k].mean(axis=0) for k in ids])
    lo = np.array([(cells.c - cells.h)[cells.owner == k].min(axis=0) for k in ids])
    hi = np.array([(cells.c + cells.h)[cells.owner == k].max(axis=0) for k in ids])
    m = np.array([(cells.m[cells.owner == k] * vol[cells.owner == k, None]).sum(axis=0) / vol[cells.owner == k].sum() for k in ids])
    return c, (hi - lo) / 2, m


# ---------------------------------------------------------------------------------------------- main
def axis_table(bfun):
    b0, g = pl.axis_field(bfun, DEPTHS)
    return b0, np.abs(g)


def cuboid_axis_closed_form(j, a, b, c, d):
    """Polarisation j along z, block 2a x 2b x 2c: B_z on the axis at the distance d from the pole face."""
    f = lambda z: math.atan(a * b / (z * math.sqrt(a * a + b * b + z * z)))        # noqa: E731
    return j / math.pi * (f(d) - f(d + 2 * c))


def main() -> None:
    quick = "--quick" in sys.argv
    rec = Record("S01", "Plate as built: real magnet material, tolerances, slice warp, cube sorting", __file__, quick=quick, seed=SEED)
    t0 = time.time()
    import magpylib as magpy

    # inputs that the design basis does not hold
    rec.input("recoil_permeability_parallel", 1 + CHI_PAR, "L: Vacuumschmelze brochure PD002 (2015), p. 52: reversible permeability about 1.05 for NdFeB; "
              "consistent with the Arnold N52 sheet rev. 210802 (Br max 1480 mT with HcB max 1122 kA/m is a line of slope 1.05)")
    rec.input("recoil_permeability_perpendicular", 1 + CHI_PERP, "L, not from a manufacturer's sheet: Katter, IEEE Trans. Magn. 41 (2005) 3853, abstract as indexed: "
              "1.12 to 1.17 across the easy axis, 1.03 to 1.05 along; full text not opened. The magnet memo uses 1.15. Range is run as a sensitivity")
    rec.input("hcj_min_20C_A_per_m", HCJ_MIN_20C, "L: Arnold N52 sheet rev. 210802 (11,000 Oe, 875 kA/m minimum)")
    rec.input("hcj_temperature_coefficient_per_K", ALPHA_HCJ, "L: Arnold N52 sheet rev. 210802 (-0.62 %/C between 20 and 60 C)")
    rec.input("opposing_field_allowance_A_per_m", H_ALLOWANCE, "L: Vacuumschmelze brochure PD002 (2015), section 5.2: about 150 kA/m of additional opposing field for long-term stability")
    rec.input("knee_check_temperature_C", T_USE, "brief of this study: 35 C")
    classes = tolerance_classes()
    rec.input("cube_classes", {k: {a: v for a, v in c.items()} for k, c in classes.items()},
              "REQ-PLT-008 and REQ-PLT-004 (limits read from the requirement texts; taken as uniform within the limits). E, not in the basis: "
              "spread of the moment inside one lot +-1 % (as bought), chain position in the jig +-0.05 mm, face flatness +-0.02 mm; "
              "joints uniform between the nominal 0.05 mm (the film) and the 0.10 mm maximum; lot remanence uniform in plate_remanence_range_T")

    # ------------------------------------------------------------------ V solver checks
    c, h, e, mr = pl.plate_cubes(NX, NY, EDGE, JOINT, FACE, BR)
    rigid = pl.Cells(c, h, e, mr)
    col = magpy.Collection(*[magpy.magnet.Cuboid(polarization=(BR, 0, 0), dimension=(EDGE,) * 3, position=tuple(p)) for p in c])
    rng = np.random.default_rng(SEED)
    pts = np.column_stack([rng.uniform(-0.015, 0.015, 400), rng.uniform(-0.015, 0.015, 400), rng.uniform(0.003, 0.022, 400)])
    sub = pl.subdivide(c, h, e, mr, 2)
    ref = col.getB(pts)
    rec.validate("rigid plate (cubes split into 8 cells, chi = 0): B at 400 points of the sensitive volume against magpylib",
                 value=float(np.abs(pl.bfield(pts, sub) - ref).max() / np.abs(ref).max()), expected=0.0, tolerance=1e-4,
                 reference="magpylib Cuboid, largest vector error over largest |B|", relative=False)
    one = pl.Cells([[0, 0, 0]], [[2e-3, 3e-3, 5e-3]], [[0, 0, 1.0]], [1.2 / pl.MU0])
    rec.validate("uniformly magnetised cuboid 4 x 6 x 10 mm: B on the axis 3 mm above the pole face against the closed form",
                 value=float(pl.bfield([[0, 0, 8e-3]], one)[0, 2]), expected=cuboid_axis_closed_form(1.2, 2e-3, 3e-3, 5e-3, 3e-3), tolerance=1e-9,
                 reference="arctangent formula of the block magnet")
    rec.validate("demagnetising factor at the centre of a cube", value=float(pl.ntensor(np.zeros(3), np.ones(3))[0]), expected=1 / 3, tolerance=1e-12,
                 reference="1/3 by symmetry")

    def sphere(nd, chi_par, chi_perp, h_ext=None):
        u = ((np.arange(nd) + 0.5) / nd - 0.5) * 2
        g = np.stack(np.meshgrid(u, u, u, indexing="ij"), -1).reshape(-1, 3)
        g = g[np.linalg.norm(g, axis=1) <= 1.0]
        s = pl.Cells(g, np.full(3, 1.0 / nd), [[1.0, 0, 0]], [1.0])
        return pl.solve(s, chi_par, chi_perp, h_ext=None if h_ext is None else np.tile(h_ext, (len(s), 1)))

    nd = 10 if quick else 12
    s1 = sphere(nd, 1.0, 1.0)
    rec.validate(f"permeable sphere in its own field (mu_r = 2, {len(s1)} cells): mean magnetisation over remanent magnetisation",
                 value=float(s1.m[:, 0].mean()), expected=1 / (1 + 1.0 / 3), tolerance=5e-3, reference="closed form 1 / (1 + chi / 3)")
    s2 = sphere(nd, CHI_PAR, CHI_PERP, h_ext=[0.0, 0.0, 1.0])
    rec.validate("anisotropic sphere (mu 1.05 along, 1.15 across): magnetisation along the easy axis", value=float(s2.m[:, 0].mean()),
                 expected=1 / (1 + CHI_PAR / 3), tolerance=5e-3, reference="closed form")
    rec.validate("anisotropic sphere: magnetisation induced across the easy axis by a uniform applied field", value=float(s2.m[:, 2].mean()),
                 expected=CHI_PERP / (1 + CHI_PERP / 3), tolerance=5e-3, reference="closed form chi / (1 + chi / 3)")
    b_r, g_r = axis_table(lambda p: pl.bfield(p, rigid))
    rec.validate("rigid plate: B0 on the axis at the four depths against the design-basis table", value=float(np.max(np.abs(b_r / np.array(B["plate_b0_on_axis_T"]) - 1))),
                 expected=0.0, tolerance=1e-4, reference="plate_b0_on_axis_T (c1, magpylib)", relative=False)
    rec.validate("rigid plate: gradient at the four depths against the design-basis table", value=float(np.max(np.abs(g_r / np.array(B["plate_gradient_T_per_m"]) - 1))),
                 expected=0.0, tolerance=1e-3, reference="plate_gradient_T_per_m (c1; the table has four digits)", relative=False)
    # checks of the code that turns fields and random numbers into results
    lim = cube_limits()
    seen_b, seen_s = sampler_limits(classes["as bought"]), sampler_limits(classes["sorted"])
    for label, seen, k in (("as bought", seen_b, 0), ("sorted", seen_s, 3)):
        rec.validate(f"sampler, cubes {label}: largest direction error in 20 plates against the limit of REQ-PLT-008 (degrees)", value=seen["angle_deg"], expected=lim[k + 1],
                     tolerance=0.02, reference="requirement text; 2,560 uniform draws come within 2 % of their limit")
        rec.validate(f"sampler, cubes {label}: largest size error in 20 plates against the limit of REQ-PLT-008 (mm)", value=seen["size_m"] / mm, expected=lim[k + 2],
                     tolerance=0.02, reference="requirement text")
    rec.validate("sampler, both classes: largest moment error in 20 plates against the acceptance limit of REQ-PLT-008", value=max(seen_b["moment"], seen_s["moment"]),
                 expected=lim[0] / 100, tolerance=0.02, reference="requirement text")
    rec.validate("sampler, sorted cubes: largest moment spread inside a plate against twice the sorting limit", value=seen_s["moment_spread_in_a_plate"],
                 expected=2 * lim[3] / 100, tolerance=0.05, reference="requirement text; 64 uniform draws span 97 % of their range")
    ref2 = nominal_reference(2)
    shear = math.tan(math.radians(1.0))
    m_shear = plate_metrics(lambda p: pl.bfield(p + shear * p[:, :1] * np.array([0.0, 0.0, 1.0]), ref2["cells"]), ref2)
    rec.validate("slice figures: tilt of the slice of a plate whose field is the nominal field sheared by 1 degree along B0", value=m_shear["tilt_deg"], expected=1.0,
                 tolerance=1e-3, reference="construction")
    rec.validate("slice figures: rms warp over the window of the same plate", value=m_shear["warp_window_rms"], expected=shear * B["perf_window_diameter_m"] / 2 * math.sqrt(12 / 37),
                 tolerance=1e-3, reference="tan(1 degree) x rms of x over the 37 points of the window = radius x sqrt(12 / 37)")
    rec.validate("knee: opposing field allowed at 35 C", value=knee_allowed(35.0), expected=643.625e3, tolerance=1e-9,
                 reference="by hand from the data-sheet values: 875 kA/m x (1 - 0.0062 x 15) - 150 kA/m")
    rec.validate("knee: temperature at which that field reaches the allowance", value=knee_temperature(knee_allowed(35.0)), expected=35.0, tolerance=1e-9, reference="inverse of the line above")

    # ------------------------------------------------------------------ A nominal plate with real material
    grids = (2, 4) if quick else (2, 4, 6)
    conv, sol = {}, {}
    for n in grids:
        cells, ops = pl.nominal_plate(NX, NY, EDGE, JOINT, FACE, BR, n, CHI_PAR, CHI_PERP)
        b_n, g_n = axis_table(lambda p, cc=cells, oo=ops: pl.bfield(p, cc, oo))
        conv[n] = dict(b0_T=b_n, grad=g_n, moment=float(cells.moment(ops)[0]), h_par_min=float(cells.h_int[:, 0].min()))
        sol[n] = (cells, ops)
        print(f"  nominal, {n}^3 cells per cube: B0 {np.round(b_n * 1e3, 4)} mT, {time.time() - t0:.0f} s", flush=True)
    n_best = grids[-1]
    cells, ops = sol[n_best]
    bfun = lambda p: pl.bfield(p, cells, ops)       # noqa: E731
    b_p, g_p = conv[n_best]["b0_T"], conv[n_best]["grad"]
    rec.validate(f"convergence with the subdivision: B0 at 10 mm with {grids[-2]}^3 cells per cube against {n_best}^3", value=float(conv[grids[-2]]["b0_T"][1]),
                 expected=float(b_p[1]), tolerance=1e-4, reference="finer grid")
    rec.validate(f"convergence with the subdivision: gradient at 10 mm with {grids[-2]}^3 cells per cube against {n_best}^3", value=float(conv[grids[-2]]["grad"][1]),
                 expected=float(g_p[1]), tolerance=1e-3, reference="finer grid")
    full2 = pl.solve(pl.subdivide(c, h, e, mr, 2), CHI_PAR, CHI_PERP)
    rec.validate("solver without symmetry (used for as-built plates) against the octant solve, 2^3 cells: B0 at 10 mm",
                 value=float(np.linalg.norm(pl.bfield([[0, 0, DEPTHS[1]]], full2))), expected=float(conv[2]["b0_T"][1]), tolerance=1e-9, reference="same grid, mirror operations")
    rec.output("convergence", {str(n): dict(b0_mT=(v["b0_T"] * 1e3).tolist(), gradient_T_per_m=v["grad"].tolist(), dipole_moment_A_m2=v["moment"],
                                            largest_demagnetising_field_in_a_cell_kA_per_m=-v["h_par_min"] / 1e3) for n, v in conv.items()})
    f_p = GAMMA * b_p
    table = dict(depth_mm=(DEPTHS / mm).tolist(), b0_rigid_mT=(b_r * 1e3).tolist(), b0_mT=(b_p * 1e3).tolist(), larmor_Hz=f_p.tolist(),
                 gradient_rigid_T_per_m=g_r.tolist(), gradient_T_per_m=g_p.tolist(), b0_change_percent=((b_p / b_r - 1) * 100).tolist(),
                 gradient_change_percent=((g_p / g_r - 1) * 100).tolist())
    rec.output("nominal_table_real_material", table)
    variants = {}
    n_var = 2 if quick else 4
    for label, cp, cq in (("isotropic 1.05", 0.05, 0.05), ("1.03 along, 1.12 across", 0.03, 0.12), ("1.05 along, 1.17 across", 0.05, 0.17)):
        cv, ov = pl.nominal_plate(NX, NY, EDGE, JOINT, FACE, BR, n_var, cp, cq)
        bv, gv = axis_table(lambda p, cc=cv, oo=ov: pl.bfield(p, cc, oo))
        variants[label] = dict(b0_change_percent=((bv / b_r - 1) * 100).tolist(), gradient_change_percent=((gv / g_r - 1) * 100).tolist(),
                               dipole_moment_A_m2=float(cv.moment(ov)[0]))
    rec.output("permeability_variants", variants)
    moment = conv[n_best]["moment"]
    rec.output("dipole_moment_A_m2", dict(rigid=float(rigid.moment()[0]), real_material=moment, basis=B["plate_dipole_moment_A_m2"]))
    # off-axis shifts and the frequency map
    p3 = np.array([[0, 0, DEPTHS[1]], [10 * mm, 0, DEPTHS[1]], [0, 10 * mm, DEPTHS[1]]])
    f3, f3r = GAMMA * np.linalg.norm(bfun(p3), axis=1), GAMMA * np.linalg.norm(pl.bfield(p3, rigid), axis=1)
    off = dict(x_10mm_Hz=float(f3[1] - f3[0]), y_10mm_Hz=float(f3[2] - f3[0]), x_10mm_rigid_Hz=float(f3r[1] - f3r[0]), y_10mm_rigid_Hz=float(f3r[2] - f3r[0]),
               basis_Hz=B["plate_offaxis_shift_at_10mm_Hz"])
    rec.output("offaxis_shift_at_10mm", off)
    xs, ys, zs = np.arange(0, 15.01, 2.5) * mm, np.arange(0, 15.01, 2.5) * mm, np.arange(3, 22.01, 1.0) * mm
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    mp_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    fmap = GAMMA * np.linalg.norm(bfun(mp_pts), axis=1)
    with open(HERE / "frequency_map.csv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# S01: Larmor frequency of the nominal plate with real magnet material (model, nothing measured); even in x and y\n")
        fh.write("x_mm,y_mm,depth_mm,larmor_Hz\n")
        for p, f in zip(mp_pts, fmap):
            fh.write(f"{p[0] / mm:.1f},{p[1] / mm:.1f},{p[2] / mm:.1f},{f:.1f}\n")
    surf = []        # depth of the 10 mm slice (frequency of the axis at 10 mm) across the field of view
    for x in xs:
        for y in ys:
            col_f = fmap[(np.isclose(mp_pts[:, 0], x)) & (np.isclose(mp_pts[:, 1], y))]
            surf.append((x, y, float(np.interp(-f3[0], -col_f, zs))) if col_f.max() > f3[0] > col_f.min() else (x, y, float("nan")))
    surf = np.array(surf)
    warp_nom = float(np.nanmax(np.abs(surf[(surf[:, 0] <= 10.01 * mm) & (surf[:, 1] <= 10.01 * mm), 2] - DEPTHS[1])))
    rec.output("nominal_depth_warp_within_10mm_off_axis_mm", warp_nom / mm)
    # demagnetising field against the knee
    hpar = -cells.h_int[:, 0]
    limit_use = knee_allowed(T_USE)
    pf = pole_face_points(cells)
    h_face = float((-pl.hfield_inside(pf, cells, ops)[:, 0]).max())
    h_face_rigid = float((-pl.hfield_inside(pf, rigid)[:, 0]).max())
    rec.validate("demagnetising field of the rigid plate 1 um inside its end pole face against magpylib", value=h_face_rigid, expected=float((-col.getH(pf)[:, 0]).max()),
                 tolerance=1e-6, reference="magpylib Cuboid, H inside the magnet")
    far_a, far_d = NY * (EDGE + JOINT) - JOINT, NX * (EDGE + JOINT) - JOINT
    rec.validate("the same field over the magnetisation against a solid block at the centre of its end face", value=h_face_rigid / (BR / pl.MU0),
                 expected=0.5 + math.atan(far_a * EDGE / (2 * far_d * math.sqrt(4 * far_d**2 + far_a**2 + EDGE**2))) / math.pi, tolerance=0.01,
                 reference="1/2 from the near pole face plus the solid angle of the far pole face over 4 pi; the joints and the place off the centre change it by 0.1 %")
    up = BR_MAX / BR
    knee = dict(largest_cell_average_kA_per_m=float(hpar.max() / 1e3), mean_kA_per_m=float(hpar.mean() / 1e3), cell_edge_mm=EDGE / n_best / mm,
                just_inside_the_end_pole_faces_kA_per_m=dict(real_material=h_face / 1e3, rigid=h_face_rigid / 1e3, rigid_over_magnetisation=h_face_rigid / (BR / pl.MU0),
                                                             real_material_upper_remanence=h_face * up / 1e3, rigid_upper_remanence=h_face_rigid * up / 1e3),
                hcj_min_at_35C_kA_per_m=(limit_use + H_ALLOWANCE) / 1e3, allowed_at_35C_kA_per_m=limit_use / 1e3,
                fraction_of_volume_above_400_kA_per_m=float(np.mean(hpar > 400e3)),
                magnet_temperature_at_which_the_allowance_is_reached_C=dict(
                    largest_cell_average=float(knee_temperature(hpar.max())), pole_face_real_material=knee_temperature(h_face),
                    pole_face_real_material_upper_remanence=knee_temperature(h_face * up), pole_face_rigid_upper_remanence=knee_temperature(h_face_rigid * up)))
    rec.output("demagnetising_field_along_the_easy_axis", knee)

    # ------------------------------------------------------------------ B sensitivities (octant solve, 4^3 cells)
    def variant(**kw):
        a = dict(nx=NX, joint=JOINT, face=FACE, br=BR)
        a.update(kw)
        cv, ov = pl.nominal_plate(a["nx"], NY, EDGE, a["joint"], a["face"], a["br"], n_var, CHI_PAR, CHI_PERP)
        return axis_table(lambda p: pl.bfield(p, cv, ov)), cv, ov

    (b4, g4), _, _ = variant()
    sens = {}
    for label, kw in (("joints 0.10 mm", dict(joint=JOINT_MAX)), ("cubes touching", dict(joint=0.0)), ("face 1 mm further", dict(face=FACE + 1 * mm)),
                      ("remanence 1.42 T", dict(br=B["plate_remanence_range_T"][0])), ("remanence 1.48 T", dict(br=B["plate_remanence_range_T"][1]))):
        (bv, gv), _, _ = variant(**kw)
        sens[label] = dict(b0_change_percent=((bv / b4 - 1) * 100).tolist(), gradient_change_percent=((gv / g4 - 1) * 100).tolist())
    tc = B["plate_temperature_coefficient_per_K"]
    sens["uniform +1 K"] = dict(b0_change_percent=[tc * 100] * 4, gradient_change_percent=[tc * 100] * 4,
                                depth_shift_mm=(tc * b_p / g_p / mm).tolist(), note="the model is linear in the remanence")
    for label, axis_k, span in (("1 K along B0, end to end", 0, NX * (EDGE + JOINT)), ("1 K across, side to side", 1, NY * (EDGE + JOINT)),
                                ("1 K through the thickness, skin side warmer", 2, EDGE)):
        sub2 = pl.subdivide(c, h, e, mr, 2)
        centre = np.array([0, 0, -FACE - EDGE / 2])
        sub2.mr = sub2.mr * (1 + tc * (sub2.c[:, axis_k] - centre[axis_k]) / span)
        solved = pl.solve(sub2, CHI_PAR, CHI_PERP)
        m = plate_metrics(lambda p, cc=solved: pl.bfield(p, cc), ref2)
        sens[label] = dict(b0_change_percent=((m["b0"] / ref2["b0"] - 1) * 100).tolist(), depth_error_on_axis_at_10mm_mm=m["dz_axis_raw"] / mm,
                           slice_tilt_deg=m["tilt_deg"], warp_over_window_rms_mm=m["warp_window_rms"] / mm)
    rec.output("sensitivities", sens)
    dsens = direction_sensitivity(c, h)
    near = np.argsort(np.hypot(c[:, 0], c[:, 1]), kind="stable")[:4]
    rec.output("gradient_change_for_one_cube_next_to_the_axis_turned_by_1_degree_percent",
               (np.abs(dsens[near]).max(axis=(0, 1)) * math.radians(1.0) / g_r * 100).tolist())
    joint_loss = float(np.max(np.abs(sens["joints 0.10 mm"]["b0_change_percent"])) / 100)

    # ------------------------------------------------------------------ E cassettes with 7 and 6 cubes along B0
    cass = {}
    c1 = json.loads((ROOT / "studies/design_basis/_chief/c1_baseline_head/results.json").read_text(encoding="utf-8"))["cassettes"]
    worst_c1 = 0.0
    for nx in B["plate_alternative_cubes_along_b0_count"]:
        cr = pl.Cells(*pl.plate_cubes(nx, NY, EDGE, JOINT, FACE, BR))
        br_, gr_ = axis_table(lambda p, cc=cr: pl.bfield(p, cc))
        (bv, gv), cv, ov = variant(nx=nx)
        ref_c1 = c1[f"{nx}x8x1"]["A_axis"]
        worst_c1 = max(worst_c1, float(np.max(np.abs(br_ * 1e3 / np.array(ref_c1["b0_mT"]) - 1))))
        cass[f"{nx} along B0"] = dict(depth_mm=(DEPTHS / mm).tolist(), b0_rigid_mT=(br_ * 1e3).tolist(), b0_mT=(bv * 1e3).tolist(), larmor_Hz=(GAMMA * bv).tolist(),
                                      gradient_rigid_T_per_m=gr_.tolist(), gradient_T_per_m=gv.tolist(), b0_change_percent=((bv / br_ - 1) * 100).tolist(),
                                      gradient_change_percent=((gv / gr_ - 1) * 100).tolist(), dipole_moment_A_m2=float(cv.moment(ov)[0]),
                                      largest_demagnetising_field_in_a_cell_kA_per_m=float(-cv.h_int[:, 0].min() / 1e3))
    rec.validate("rigid cassettes with 7 and 6 cubes along B0: B0 against the chief engineer's results (c1)", value=worst_c1, expected=0.0, tolerance=1e-4,
                 reference="studies/design_basis/_chief/c1_baseline_head/results.json", relative=False)
    rec.output("cassettes", cass)

    # ------------------------------------------------------------------ C Monte Carlo
    n_plates, n_src, n_variant, step = (12, 2, 2, 3) if quick else (2000, 300, 500, 10)
    chunks = [(i, min(n, i + step), group) for group, n in (("main", n_plates), ("sources", n_src), ("variants", n_variant)) for i in range(0, n, step)]
    var_classes = variant_classes()
    rec.input("variant_classes", {k: dict(v) for k, v in var_classes.items()}, "other readings of REQ-PLT-008 and of the placement rule, run with fewer plates beside the main classes")
    rows = []
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for k, part in enumerate(pool.imap(mc_task, chunks)):
            rows.extend(part)
            if k % 20 == 0:
                print(f"  Monte Carlo: chunk {k + 1} of {len(chunks)}, {time.time() - t0:.0f} s", flush=True)
    tol_b, tol_fit, tol_g = B["plate_b0_tolerance_as_built_fraction"], B["plate_b0_tolerance_after_scale_fit_fraction"], B["plate_gradient_tolerance_fraction"]
    b_basis, g_basis = np.array(B["plate_b0_on_axis_T"]), np.array(B["plate_gradient_T_per_m"])
    corr_b, corr_g = b_p / ref2["b0"], g_p / np.abs(ref2["g"])            # removes the bias of the coarse grid of the Monte Carlo
    mc, mc_variants, picks = {}, {}, {}
    pct = lambda a, q: np.percentile(a, q, axis=0).tolist()               # noqa: E731
    for name in list(classes) + list(var_classes):
        sel = [r for r in rows if r["cls"] == name]
        b0 = np.array([r["b0"] for r in sel]) * corr_b
        g = np.abs(np.array([r["g"] for r in sel])) * corr_g
        dev_b, dev_g = b0 / b_basis - 1, g / g_basis - 1
        scale = np.sum(b0 * b_basis, axis=1) / np.sum(b_basis**2)
        dev_fit = b0 / (scale[:, None] * b_basis) - 1
        dev_g_fit = g / (scale[:, None] * g_basis) - 1
        d = dict(plates=len(sel),
                 b0_deviation_percent=dict(mean=(dev_b.mean(axis=0) * 100).tolist(), std=(dev_b.std(axis=0) * 100).tolist(),
                                           p2_5=pct(dev_b * 100, 2.5), p97_5=pct(dev_b * 100, 97.5)),
                 gradient_deviation_percent=dict(mean=(dev_g.mean(axis=0) * 100).tolist(), std=(dev_g.std(axis=0) * 100).tolist(),
                                                 p2_5=pct(dev_g * 100, 2.5), p97_5=pct(dev_g * 100, 97.5)),
                 gradient_abs_deviation_p95_percent=pct(np.abs(dev_g) * 100, 95), b0_abs_deviation_p95_percent=pct(np.abs(dev_b) * 100, 95),
                 gradient_abs_deviation_after_scale_fit_p95_percent=pct(np.abs(dev_g_fit) * 100, 95),
                 b0_largest_deviation_p95_percent=float(np.percentile(np.abs(dev_b).max(axis=1), 95) * 100),
                 b0_largest_deviation_after_scale_fit_p95_percent=float(np.percentile(np.abs(dev_fit).max(axis=1), 95) * 100),
                 gradient_largest_deviation_p95_percent=float(np.percentile(np.abs(dev_g).max(axis=1), 95) * 100),
                 gradient_largest_deviation_after_scale_fit_p95_percent=float(np.percentile(np.abs(dev_g_fit).max(axis=1), 95) * 100),
                 yield_b0_as_built=float(np.mean(np.abs(dev_b).max(axis=1) <= tol_b)),
                 yield_b0_as_built_if_the_table_is_centred_on_the_mean_plate=float(np.mean(np.abs(dev_b - dev_b.mean(axis=0)).max(axis=1) <= tol_b)),
                 yield_b0_after_scale_fit=float(np.mean(np.abs(dev_fit).max(axis=1) <= tol_fit)),
                 yield_gradient_as_built=float(np.mean(np.abs(dev_g).max(axis=1) <= tol_g)),
                 yield_gradient_after_scale_fit=float(np.mean(np.abs(dev_g_fit).max(axis=1) <= tol_g)),
                 scale_factor=dict(mean=float(scale.mean()), std=float(scale.std()), p2_5=float(np.percentile(scale, 2.5)), p97_5=float(np.percentile(scale, 97.5))))
        for key in ("dz_axis_raw", "dz_window_rms_raw", "dz_fov_max_raw", "dz_axis_fit", "dz_window_rms_fit", "dz_fov_max_fit", "warp_window_rms"):
            a = np.abs(np.array([r[key] for r in sel])) / mm
            d[key + "_mm"] = dict(median=float(np.median(a)), p95=float(np.percentile(a, 95)), max=float(a.max()))
        for key in ("df_fov_max_raw", "df_fov_max_fit"):
            a = np.array([r[key] for r in sel])
            d[key + "_Hz"] = dict(median=float(np.median(a)), p95=float(np.percentile(a, 95)))
        tilt = np.array([r["tilt_deg"] for r in sel])
        d["slice_tilt_deg"] = dict(median=float(np.median(tilt)), p95=float(np.percentile(tilt, 95)))
        (mc if name in classes else mc_variants)[name] = d
        warp = np.array([r["warp_window_rms"] for r in sel])
        order = np.argsort(warp)
        picks[name] = {"median": sel[order[len(order) // 2]]["index"], "95th percentile": sel[order[int(0.95 * (len(order) - 1))]]["index"]}
        print(f"  {name}: B0 yield {d['yield_b0_as_built']:.3f} as built, {d['yield_b0_after_scale_fit']:.3f} after the scale fit; "
              f"gradient yield {d['yield_gradient_as_built']:.3f}; warp median {d['warp_window_rms_mm']['median']:.3f} mm", flush=True)
    budget = {}
    for src in SOURCES:
        sel = [r for r in rows if r["cls"] == src]
        b0 = np.array([r["b0"] for r in sel]) / ref2["b0"] - 1
        g = np.array([r["g"] for r in sel]) / ref2["g"] - 1
        budget[src] = dict(plates=len(sel), b0_mean_percent=(b0.mean(axis=0) * 100).tolist(), b0_std_percent=(b0.std(axis=0) * 100).tolist(),
                           gradient_mean_percent=(g.mean(axis=0) * 100).tolist(), gradient_std_percent=(g.std(axis=0) * 100).tolist(),
                           warp_window_rms_median_mm=float(np.median([r["warp_window_rms"] for r in sel]) / mm))
    rec.output("error_budget_cubes_as_bought_one_source_at_a_time", budget)
    # checks of the sampler and of the statistics against closed forms
    lots = [r for r in rows if r["cls"] == "lot remanence"]
    lo_hi = [moment_band(r["lot"], classes["as bought"]) for r in lots]
    rec.validate("plates that differ in the lot remanence only: B0 over nominal against the mean cube moment of the lot, largest difference",
                 value=float(max(abs(r["b0"][1] / ref2["b0"][1] - (lo + hi) / 2) for r, (lo, hi) in zip(lots, lo_hi))), expected=0.0, tolerance=1e-9, relative=False,
                 reference="the model is linear in the remanence")
    scale_sorted = [classes["sorted"][k] / classes["as bought"][k] for k in ("moment_within", "angle", "size")]
    by_budget = {"as bought": budget_yield(budget, classes["as bought"], [1.0, 1.0, 1.0], b_p / b_basis - 1, tol_b),
                 "sorted": budget_yield(budget, classes["sorted"], scale_sorted, b_p / b_basis - 1, tol_b),
                 "sorted, without the incoming acceptance": budget_yield(budget, var_classes["sorted, without the incoming acceptance"], scale_sorted, b_p / b_basis - 1, tol_b)}
    rec.output("yield_b0_as_built_from_the_budget_by_depth", {k: v.tolist() for k, v in by_budget.items()})
    if not quick:
        m_lot = lot_mean_moment(classes["as bought"])
        rec.validate("lot remanence alone: standard deviation of B0 over 300 plates against the closed form for lots spread evenly over the band (%)",
                     value=budget["lot remanence"]["b0_std_percent"][1], expected=float(m_lot.std() * 100), tolerance=0.10, reference="mean cube moment of a lot, cut by the acceptance; 300 samples")
        first = np.sqrt((dsens**2).sum(axis=(0, 1))) * classes["as bought"]["angle"] / math.sqrt(3) / g_r * 100
        rec.validate("cube direction alone: standard deviation of the gradient at 5 mm over 300 plates against the first-order rigid estimate (%)",
                     value=budget["cube direction"]["gradient_std_percent"][0], expected=float(first[0]), tolerance=0.10,
                     reference="root sum of squares of the 128 direction sensitivities x limit / sqrt(3); real material damps a turned cube by about 5 %")
        rec.output("gradient_std_from_cube_direction_first_order_percent", first.tolist())
        for name in ("as bought", "sorted"):
            rec.validate(f"B0 yield as built, cubes {name}: class Monte Carlo against the one-source budget with the lot in closed form (worst depth)",
                         value=mc[name]["yield_b0_as_built"], expected=float(by_budget[name].min()), tolerance=0.03, relative=False,
                         reference="independent of the class Monte Carlo; the budget takes the worst depth only and normal spreads")
    else:
        rec.note("quick run: the statistical checks of the error budget need the 300 plates per source of the full run")
    mc["sorted_over_as_bought_warp_ratio"] = mc["sorted"]["warp_window_rms_mm"]["median"] / mc["as bought"]["warp_window_rms_mm"]["median"]
    rec.output("monte_carlo", mc)
    rec.output("monte_carlo_variants", mc_variants)

    # ------------------------------------------------------------------ D slice purity (full run only)
    purity = {}
    main_classes = {k: v for k, v in classes.items() if not v["place"]}
    if not quick:
        tasks = [("nominal, rigid", c, h, np.tile([BR / pl.MU0, 0, 0], (len(c), 1)), True),
                 ("nominal, real material", *cube_level(full2), True)]
        for name, cls in main_classes.items():
            for which, idx in picks[name].items():
                cc, hh, ee, mm_r, _ = sample_plate(idx, cls)
                solved = pl.solve(pl.subdivide(cc, hh, ee, mm_r, 2), CHI_PAR, CHI_PERP)
                tasks.append((f"{name}, plate with the {which} warp", *cube_level(solved), False))
        stand = pl.Cells(tasks[1][1], tasks[1][2], [[1.0, 0, 0]], [0.0])
        stand.m = tasks[1][3]
        err_cube = float(np.linalg.norm(pl.bfield([[0, 0, DEPTHS[1]]], stand)) / conv[2]["b0_T"][1] - 1)
        rec.output("cube_level_stand_in_error_of_b0_at_10mm", err_cube)
        with mp.get_context("spawn").Pool(WORKERS) as pool:
            for o in pool.imap(purity_task, tasks):
                purity[o["label"]] = {k: v for k, v in o.items() if k != "label"}
                print("  slice at 10 mm,", o["label"], {k: round(v, 3) for k, v in purity[o["label"]].items()}, flush=True)
        ref_p = c1["8x8x1"]["B_slice_at_10mm"]
        rec.validate("slice purity at 10 mm of the rigid nominal plate (panel's slice calculator with this field) against c1",
                     value=purity["nominal, rigid"]["purity"], expected=ref_p["fraction_within_pm1mm"], tolerance=5e-3,
                     reference="studies/design_basis/_chief/c1_baseline_head/results.json")
        rec.output("slice_at_10mm", purity)
    else:
        rec.note("quick run: slice purity is not computed")

    # ------------------------------------------------------------------ requirements
    dev_nom_b, dev_nom_g = float(np.max(np.abs(b_p / b_basis - 1))), float(np.max(np.abs(g_p / g_basis - 1)))
    ab, so, abp, sop = (mc[k] for k in classes)
    rec.require("REQ-PLT-002", "demagnetising field along the easy axis just inside the end pole faces at 35 C, rigid magnetisation at the upper remanence of 1.48 T",
                value=h_face_rigid * up, unit="A/m", limit=limit_use, comparison="<=",
                note=f"real material: {h_face / 1e3:.0f} kA/m at 1.45 T, {h_face * up / 1e3:.0f} kA/m at 1.48 T; largest cell average {hpar.max() / 1e3:.0f} kA/m with "
                     f"{EDGE / n_best / mm:.2f} mm cells; allowed = minimum HcJ at 35 C less 150 kA/m; the allowance is reached at {knee_temperature(h_face_rigid * up):.0f} C "
                     f"(rigid, 1.48 T) to {knee_temperature(h_face):.0f} C (real material, 1.45 T)")
    br_half = (B["plate_remanence_range_T"][1] - B["plate_remanence_range_T"][0]) / 2 / BR
    rec.require("REQ-PLT-003", "B0 loss when every joint is at the 0.10 mm maximum, against the share of the as-built tolerance left by the remanence band",
                value=joint_loss, unit="fraction", limit=tol_b - br_half, comparison="<=",
                note="largest of the four depths; the basis budget is remanence 2.1 % plus joints 1 %")
    rec.require("REQ-PLT-003", "B0 and gradient change at 10 mm per 0.1 mm of joint (basis text: -2.0 % and -3.4 %)",
                value=[2 * sens["joints 0.10 mm"]["b0_change_percent"][1], 2 * sens["joints 0.10 mm"]["gradient_change_percent"][1]], unit="% per 0.1 mm")
    rec.require("REQ-PLT-005", "nominal B0 with real magnet material: largest deviation from the basis table at the four depths",
                value=dev_nom_b, unit="fraction", limit=tol_b, comparison="<=", note="recoil permeability 1.05 along and 1.15 across the easy axis")
    rec.require("REQ-PLT-005", "as built, cubes as bought: largest B0 deviation from the basis table, 95th percentile of plates",
                value=ab["b0_largest_deviation_p95_percent"] / 100, unit="fraction", limit=tol_b, comparison="<=",
                note=f"yield {ab['yield_b0_as_built']:.3f}; 20 C; lot remanence uniform over the data-sheet band; from the budget {by_budget['as bought'].min():.3f}")
    rec.require("REQ-PLT-005", "as built, sorted cubes: largest B0 deviation from the basis table, 95th percentile of plates",
                value=so["b0_largest_deviation_p95_percent"] / 100, unit="fraction", limit=tol_b, comparison="<=",
                note=f"yield {so['yield_b0_as_built']:.3f} (from the budget {by_budget['sorted'].min():.3f}); without the incoming acceptance of +-{cube_limits()[0]:g} %: "
                     f"{mc_variants['sorted, without the incoming acceptance']['b0_largest_deviation_p95_percent'] / 100:.4f}, yield "
                     f"{mc_variants['sorted, without the incoming acceptance']['yield_b0_as_built']:.3f} ({n_variant} plates)")
    rec.require("REQ-PLT-005", "after one fitted scale factor, cubes as bought: largest B0 deviation, 95th percentile of plates",
                value=ab["b0_largest_deviation_after_scale_fit_p95_percent"] / 100, unit="fraction", limit=tol_fit, comparison="<=",
                note=f"yield {ab['yield_b0_after_scale_fit']:.3f}")
    rec.require("REQ-PLT-005", "after one fitted scale factor, sorted cubes: largest B0 deviation, 95th percentile of plates",
                value=so["b0_largest_deviation_after_scale_fit_p95_percent"] / 100, unit="fraction", limit=tol_fit, comparison="<=",
                note=f"yield {so['yield_b0_after_scale_fit']:.3f}; as built {so['yield_b0_as_built']:.3f}")
    rec.require("REQ-PLT-006", "nominal Larmor frequency with real magnet material: largest deviation from the basis table",
                value=float(np.max(np.abs(f_p / np.array(B["plate_larmor_Hz"]) - 1))), unit="fraction", limit=tol_b, comparison="<=")
    rec.require("REQ-PLT-007", "nominal gradient with real magnet material: largest deviation from the basis table at the four depths",
                value=dev_nom_g, unit="fraction", limit=tol_g, comparison="<=")
    rec.require("REQ-PLT-007", "as built, cubes as bought: largest gradient deviation, 95th percentile of plates",
                value=ab["gradient_largest_deviation_p95_percent"] / 100, unit="fraction", limit=tol_g, comparison="<=",
                note=f"yield {ab['yield_gradient_as_built']:.3f}; after the scale fit {ab['yield_gradient_after_scale_fit']:.3f}")
    rec.require("REQ-PLT-007", "as built, sorted cubes: largest gradient deviation, 95th percentile of plates",
                value=so["gradient_largest_deviation_p95_percent"] / 100, unit="fraction", limit=tol_g, comparison="<=",
                note=f"yield {so['yield_gradient_as_built']:.3f}; the 5 mm station is the worst: the gradient there follows the direction error of the cubes next to the axis")
    v_perfect, v_fine = mc_variants["sorted, placed, perfect measurement"], mc_variants["sorted, placed, direction measured to +-0.1 degree"]
    rec.require("REQ-PLT-007", "simulated fix: sorted cubes, those with the smallest measured deviations placed nearest to the axis, direction measured to +-0.2 degree; "
                "largest gradient deviation, 95th percentile",
                value=sop["gradient_largest_deviation_p95_percent"] / 100, unit="fraction", limit=tol_g, comparison="<=",
                note=f"yield {sop['yield_gradient_as_built']:.3f}; by depth, 95th percentile of |deviation| {np.round(sop['gradient_abs_deviation_p95_percent'], 1).tolist()} %; "
                     f"after the scale factor {sop['gradient_largest_deviation_after_scale_fit_p95_percent']:.1f} %; direction measured to +-0.1 degree: "
                     f"{v_fine['gradient_largest_deviation_p95_percent']:.1f} %, measured exactly: {v_perfect['gradient_largest_deviation_p95_percent']:.1f} % ({n_variant} plates each); "
                     f"the same rule with cubes as bought: {abp['gradient_largest_deviation_p95_percent']:.1f} %, yield {abp['yield_gradient_as_built']:.3f}")
    s_ab, s_so = mc_variants["as bought, limits read as standard deviations"], mc_variants["sorted, limits read as standard deviations"]
    warp_s9 = float(re.findall(r"by ([0-9.]+) mm rms", B["requirements"]["REQ-PLT-008"]["basis"])[0])
    rec.require("REQ-PLT-008", "slice warp over the 15 mm window at 10 mm, rms, median plate: cubes as bought and sorted",
                value=[ab["warp_window_rms_mm"]["median"], so["warp_window_rms_mm"]["median"]], unit="mm",
                note=f"95th percentile {ab['warp_window_rms_mm']['p95']:.3f} and {so['warp_window_rms_mm']['p95']:.3f} mm; ratio sorted over as bought "
                     f"{mc['sorted_over_as_bought_warp_ratio']:.2f} (basis text: half); the basis quotes {warp_s9:g} mm for catalogue cubes, from a model that "
                     f"took the same numbers as standard deviations")
    rec.require("REQ-PLT-008", "the same with the numbers of the requirement read as standard deviations (as system study s9 did): cubes as bought and sorted",
                value=[s_ab["warp_window_rms_mm"]["median"], s_so["warp_window_rms_mm"]["median"]], unit="mm",
                note=f"{n_variant} plates each; largest gradient deviation, 95th percentile: {s_ab['gradient_largest_deviation_p95_percent']:.1f} % and "
                     f"{s_so['gradient_largest_deviation_p95_percent']:.1f} %; B0 inside +-3 %: {s_ab['yield_b0_as_built']:.3f} and {s_so['yield_b0_as_built']:.3f}. "
                     f"The requirement does not say which reading holds")
    warp_txt = float(re.findall(r"depth warp up to ([0-9.]+) mm", B["requirements"]["REQ-PLT-012"]["value"])[0])
    rec.require("REQ-PLT-012", "off-axis frequency shift at depth 10 mm with real magnet material: x = 10 mm and y = 10 mm",
                value=[off["x_10mm_Hz"], off["y_10mm_Hz"]], unit="Hz", note=f"basis {B['plate_offaxis_shift_at_10mm_Hz']}")
    rec.require("REQ-PLT-012", "depth warp of the nominal 10 mm slice within 10 mm of the axis", value=warp_nom, unit="m",
                note=f"requirement text: up to {warp_txt:g} mm, which is the frequency shift over the gradient on the axis; following the curved surface gives {warp_nom / mm:.2f} mm")
    rec.require("REQ-PLT-012", "depth error left in the field of view at 10 mm when the nominal map with one scale factor is used, 95th percentile: as bought and sorted",
                value=[ab["dz_fov_max_fit_mm"]["p95"], so["dz_fov_max_fit_mm"]["p95"]], unit="mm",
                note=f"slice thickness {B['seq_slice_fwhm_m'][1] / mm:.2f} mm (FWHM); the measured map is needed for cubes as bought")

    # ------------------------------------------------------------------ figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    zz = np.linspace(3, 22, 39) * mm
    bz, gzz = pl.axis_field(bfun, zz)
    bzr, gzr = pl.axis_field(lambda p: pl.bfield(p, rigid), zz)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    ax[0].plot(zz / mm, bz * 1e3, label="real material")
    ax[0].plot(zz / mm, bzr * 1e3, "--", label="rigid (basis)")
    ax[0].plot(DEPTHS / mm, b_basis * 1e3, "ko", ms=4, label="basis table")
    ax[0].set(xlabel="depth (mm)", ylabel="B0 on the axis (mT)")
    ax[1].plot(zz / mm, (bz / bzr - 1) * 100, label="B0")
    ax[1].plot(zz / mm, (gzz / gzr - 1) * 100, label="gradient")
    ax[1].set(xlabel="depth (mm)", ylabel="real material against rigid (%)")
    hp = (-cells.h_int[:, 0] / 1e3)
    ax[2].hist(hp, bins=60, color="C2")
    ax[2].axvline(limit_use / 1e3, color="k", ls="--", label="allowed at 35 C")
    ax[2].set(xlabel="demagnetising field along the easy axis (kA/m)", ylabel="cells", yscale="log")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "fig_nominal.png", dpi=100)
    rec.figure("fig_nominal.png")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    fig2, ax2 = plt.subplots(1, 2, figsize=(9, 3.6))
    for name, colr in zip(classes, ("C3", "C0", "C1", "C2")):
        sel = [r for r in rows if r["cls"] == name]
        gdev = (np.abs(np.array([r["g"] for r in sel])) * corr_g / g_basis - 1) * 100
        ax2[0].hist(gdev[:, 0], bins=50, histtype="step", color=colr, label=name)
        ax2[1].plot(DEPTHS / mm, gdev.std(axis=0), "o-", color=colr, label=name)
    ax2[0].axvspan(-tol_g * 100, tol_g * 100, color="0.9")
    ax2[0].set(xlabel="gradient on the axis at 5 mm against the basis table (%)", ylabel="plates")
    ax2[1].set(xlabel="depth (mm)", ylabel="standard deviation of the gradient on the axis (%)")
    for a in ax2:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig2.tight_layout()
    fig2.savefig(HERE / "fig_gradient.png", dpi=100)
    rec.figure("fig_gradient.png")
    for name, colr in (("as bought", "C3"), ("sorted", "C0")):
        sel = [r for r in rows if r["cls"] == name]
        b0 = np.array([r["b0"] for r in sel]) * corr_b
        dev = (b0 / b_basis - 1) * 100
        scale = np.sum(b0 * b_basis, axis=1) / np.sum(b_basis**2)
        ax[0].hist(dev[:, 1], bins=40, alpha=0.6, color=colr, label=name)
        ax[1].hist(((b0 / (scale[:, None] * b_basis) - 1) * 100).ravel(), bins=40, alpha=0.6, color=colr, label=name)
        ax[2].hist(np.array([r["warp_window_rms"] for r in sel]) / mm, bins=40, alpha=0.6, color=colr, label=name)
    ax[0].axvspan(-tol_b * 100, tol_b * 100, color="0.9")
    ax[1].axvspan(-tol_fit * 100, tol_fit * 100, color="0.9")
    ax[0].set(xlabel="B0 at 10 mm against the basis table (%)", ylabel="plates")
    ax[1].set(xlabel="B0 at the four depths after one scale factor (%)")
    ax[2].set(xlabel="slice warp over the window at 10 mm (mm rms)")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "fig_tolerance.png", dpi=100)
    rec.figure("fig_tolerance.png")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    sel10 = np.isclose(mp_pts[:, 2], DEPTHS[1])
    cf = ax[0].contourf(xs / mm, ys / mm, ((fmap[sel10] - f3[0]) / 1e3).reshape(len(xs), len(ys)).T, levels=20, cmap="RdBu_r")
    fig.colorbar(cf, ax=ax[0], label="frequency against the axis (kHz), depth 10 mm")
    ax[0].set(xlabel="x, along B0 (mm)", ylabel="y (mm)")
    cf = ax[1].contourf(xs / mm, ys / mm, (surf[:, 2] / mm).reshape(len(xs), len(ys)).T, levels=20, cmap="viridis")
    fig.colorbar(cf, ax=ax[1], label="depth of the 10 mm slice (mm)")
    ax[1].set(xlabel="x, along B0 (mm)", ylabel="y (mm)")
    fig.tight_layout()
    fig.savefig(HERE / "fig_map.png", dpi=100)
    rec.figure("fig_map.png")
    rec.note("Nothing here has been built or measured; every number is from this model or from the sources named under inputs.")
    in_order = pl.waiver_guard(rec, WAIVED_LINES, quick)
    rec.write()
    if not in_order:
        sys.exit("S01: a requirement line is not met that waivers.json does not name (see the notes in results.json)")


if __name__ == "__main__":
    main()
