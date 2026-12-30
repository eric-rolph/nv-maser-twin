"""S15: the maser magnet XA as built and shimmed.

    python studies/validation/S15_magnet_xa/run.py            the full study (Monte Carlo chunks that exist are reused)
    python studies/validation/S15_magnet_xa/run.py --quick    coarse grids and a handful of builds, about a minute on four threads;
                                                              everything it writes goes to out/quick/, never over the full record
    python studies/validation/S15_magnet_xa/run.py --stage mc --jobs 0:9    only Monte Carlo chunks 0 to 8 (for the cloud)

The Monte Carlo chunks in mc/ are signed with the values of the design-basis keys a build reads, the settings
and the code of the build.  When a chunk on disk was computed for something else the run stops and says what
differs; it never recomputes 900 builds unasked.  Then either
    ... run.py --recompute-chunks    rebuild them (about 80 minutes of four-thread time), or
    ... run.py --keep-chunks         use them as they are, allowed only when nothing but values of the design
                                     basis differs; the record names the difference and checks its size on paired builds.

What it does: checks the solver, solves the nominal magnet with permeable bars (converged in the cell grid),
re-cuts and re-tunes it, scans the rotation trim, rebuilds the magnet with drawn errors and takes every build
through the commissioning procedure, then writes results.json, the figures and the field maps that S16 reads.
Nothing here has been built or measured.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import commission as cm  # noqa: E402
import mc  # noqa: E402
import nominal as nm  # noqa: E402
import offset as off  # noqa: E402
import xalib as xa  # noqa: E402
from vp import Record, basis, basis_sha256  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--stage", choices=("all", "mc"), default="all")
ap.add_argument("--jobs", default="", help="first:last of the Monte Carlo chunk list (last excluded)")
ap.add_argument("--wait", type=float, default=0.0, help="seconds to wait for chunks that another job is writing before running them here")
ap.add_argument("--recompute-chunks", action="store_true", help="rebuild Monte Carlo chunks that were computed for other inputs or other code")
ap.add_argument("--keep-chunks", action="store_true", help="use chunks computed for other values of the design basis as they are, and say so in the record")
args = ap.parse_args()
T0 = time.time()
SEED = 15
b = basis()


def log(*a):
    print(f"[{time.time() - T0:7.1f} s]", *a, flush=True)


def req_number(rid, pattern, field="value", group=1):
    """A number written in the text of a requirement of the design basis (None if the text has changed)."""
    m = re.search(pattern, str(b["requirements"][rid][field]))
    return float(m.group(group).replace(",", "")) if m else None


def design_number(key, rid=None, pattern=None, field="value", scale=1.0, index=None):
    """A design number: the key of the design basis where the issue in the tree holds one, otherwise the number
    in the text of the requirement (the first issue had no key for these).  Stops when neither is there:
    no number is carried in this script as a silent replacement."""
    if key in b:
        return b[key] if index is None else b[key][index]
    v = req_number(rid, pattern, field) if rid else None
    if v is None:
        raise SystemExit(f"design basis: neither the key {key} nor the number in the text of {rid} ({pattern}) was found")
    return v * scale


# ------------------------------------------------------------------ inputs that the basis does not hold
CHI = {"isotropic": (0.05, 0.05), "anisotropic": (0.05, 0.15)}       # recoil susceptibility along / across the easy axis
MC_CHI = "anisotropic"
DENSITY = 8300.0                                                    # kg/m3, Sm2Co17
CUBE_POL = 1.30                                                     # T, NdFeB shim cube
gap_tol = design_number("mag_axial_gap_tolerance_m", "REQ-MAG-001", r"gap \+-([\d.]+) mm", "tolerance", 1e-3)
face_tol = design_number("mag_face_tolerance_m", "REQ-MAG-001", r"faces \+-([\d.]+) mm", "tolerance", 1e-3)
ASSEMBLY = dict(size_m=face_tol / 2, pocket_angle_rad=math.radians(0.2), gap_m=gap_tol / 2, reg_twist_rad=math.radians(0.05))
# set point of the rotation trim: a key of the re-issued basis; the first issue had none and the value is that of
# the second verification (C5)
SET_POINT = b.get("mag_trim_set_point_rad", math.radians(10.0))
TRIM_MAX = design_number("lock_mechanical_trim_range_rad", "REQ-LCK-002", r"\(0 to ([\d.]+) degrees\)", scale=math.pi / 180, index=1)
LIMITS = (b["shim_spread_after_shimming_max_T"], b["maser_field_spread_rms_goal_T"], b["maser_field_spread_rms_max_T"])
COARSE, BUILD_HIGH = (4, 6), (2, 3)                                  # cell grids of the per-build model: first order, higher orders
if args.quick:
    O1_GRIDS, HIGH_GRIDS, DEFECT_FINE = [(2, 4), (3, 4), (4, 4)], [(2, 3)], (4, 4)
    B_GRIDS, CHECK_GRIDS, N_CHECK, TUNE_GRID = ((3, 4), (2, 3)), ((4, 4), (2, 3)), 1, (2, 3)
    ANGLES = np.radians([0.0, 10.0, 15.0])
    JOBS = [("A", "specified", 0, 1, False, 1), ("A", "specified", 1, 1, True, 0)]
    mc.VARIANTS = {k: mc.VARIANTS[k] for k in ("map_noise_2uT", "cube_moment_20pct", "drift_3x")}
else:
    O1_GRIDS, HIGH_GRIDS, DEFECT_FINE = [(8, 12), (16, 12), (24, 12), (32, 12)], [(4, 6), (6, 8)], (24, 12)
    B_GRIDS, CHECK_GRIDS, N_CHECK, TUNE_GRID = ((12, 12), (4, 6)), ((24, 12), (4, 6)), 2, COARSE
    ANGLES = np.radians([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0])
    JOBS = ([("A", "specified", c, 50, c < 3, 48 if c == 0 else 0) for c in range(12)]
            + [("A", "selected", c, 50, False, 0) for c in range(2)] + [("A", "catalogue", c, 50, False, 0) for c in range(2)]
            + [("B", "specified", c, 50, False, 0) for c in range(2)])
OUT = HERE / "out"
WRITE = HERE                                       # where the record, the figures and the maps for S16 go
if args.quick:
    mc.MC_DIR = OUT / "mc_quick"                   # a quick run never touches the chunks of the full run,
    WRITE = OUT / "quick"                          # nor the full record, its figures or the maps that S16 reads
    WRITE.mkdir(parents=True, exist_ok=True)
TARGET = b["maser_b0_T"]
J_REM = b["mag_remanence_design_T"]
J_RIGID = J_REM * b["mag_permeability_field_factor"]


def file_sha(name):
    return hashlib.sha256((HERE / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# Every key of the design basis that enters a build of the Monte Carlo or its commissioning.  The builds get
# the basis through `b_mc`, which holds nothing else, so a key that is not listed here cannot be read unnoticed.
MC_KEYS = ("const_nv_gamma_Hz_per_T", "diamond_t2star_s", "diamond_ellipse_axes_m", "diamond_plate_thickness_m", "diamond_plate_count", "diamond_tilt_rad",
           "mag_bar_m", "mag_layer_bars_per_half_stack_count", "mag_layer_radii_m", "mag_axial_gap_m", "mag_remanence_design_T",
           "mag_registration_tilt_max_rad", "mag_registration_offset_max_m", "mag_registration_stability_rad", "mag_registration_stability_m",
           "shim_map_half_extent_m", "shim_map_points_min_count", "shim_map_noise_max_T", "shim_map_position_error_max_m",
           "shim_tray_rows_z_m", "shim_tray_sites_count", "shim_tray_radius_m", "shim_cubes_per_site_max_count", "shim_cube_edge_m",
           "shim_cube_moment_tolerance_fraction", "shim_coil_channels_count", "shim_coil_current_max_A")
b_mc = {k: b[k] for k in MC_KEYS}


def _rounded(x):
    """Floats to ten significant digits, so that 0.02e-3 / 2 and 2e-05 / 2 sign alike."""
    if isinstance(x, dict):
        return {str(k): _rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rounded(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.10g}")
    if isinstance(x, np.integer):
        return int(x)
    return x


def signed_inputs(extra, script="mc.py"):
    """What a chunk of the Monte Carlo depends on.  The design basis enters by the values of the keys a build
    reads (not by the hash of the whole file, which changes with every re-issue of any other number)."""
    return _rounded(dict(basis_values=b_mc, target_T=TARGET, set_point_rad=SET_POINT, chi=CHI[MC_CHI], coarse=[COARSE, BUILD_HIGH],
                         defect=[DEFECT_FINE, HIGH_GRIDS[-1]], assembly=ASSEMBLY, tiers=mc.TIERS, variants=mc.VARIANTS, defaults=cm.DEFAULTS,
                         cube_pol=CUBE_POL, seed=SEED, quick=args.quick,
                         code={n: file_sha(n) for n in dict.fromkeys(("xalib.py", "commission.py", "mc.py", script))}, extra=extra))


def signature(extra, script="mc.py"):
    return hashlib.sha256(json.dumps(signed_inputs(extra, script), sort_keys=True).encode()).hexdigest()[:20]


def first_signature(extra):
    """The signature of the first version of this script (it held the hash of the whole basis file).  Only used
    to recognise chunks written by it, so that they can be signed anew without being recomputed."""
    doc = dict(basis=basis_sha256(), chi=CHI[MC_CHI], coarse=[COARSE, BUILD_HIGH], defect=[DEFECT_FINE, HIGH_GRIDS[-1]],
               assembly=dict(size_m=0.05 * 1e-3 / 2, pocket_angle_rad=math.radians(0.2), gap_m=0.02 * 1e-3 / 2, reg_twist_rad=math.radians(0.05)), tiers=mc.TIERS,
               variants=mc.VARIANTS, defaults=cm.DEFAULTS, cube_pol=CUBE_POL, seed=SEED, quick=args.quick,
               code=[file_sha(n) for n in ("xalib.py", "commission.py", "mc.py")], extra=extra)
    return hashlib.sha256(json.dumps(doc, sort_keys=True, default=float).encode()).hexdigest()[:20]


# ------------------------------------------------------------------ the two magnets of the Monte Carlo
su_a = cm.Setup(b_mc, cube_pol=CUBE_POL)
mag_a = mc.Magnet(b_mc, su_a, CHI[MC_CHI], COARSE, BUILD_HIGH)
i_centre = su_a.n_slab + int(np.argmin(np.linalg.norm(su_a.map, axis=1)))
assert np.linalg.norm(su_a.points[i_centre]) < 1e-12


def prepare_a(solution=None):
    mag_a.set_defect(DEFECT_FINE, HIGH_GRIDS[-1], cache=OUT, solution=solution)
    log("magnet A ready; defect map spread", round(nm.spread(mag_a.defect[:su_a.n_slab] + [TARGET, 0, 0]) * 1e6, 3), "uT")


def prepare_b():
    """Case B (second verification, C5): outer layer at the 10 degree set point, radius re-cut for 452.10 mT."""
    o3 = np.zeros((1, 3))
    dcen = mag_a.defect[i_centre] + mag_a.model_field(mag_a.nominal, o3)[0] - nm.coarse_field(mag_a.nominal, CHI[MC_CHI], COARSE, o3)[0]
    r2 = nm.recut_radius(b, CHI[MC_CHI], COARSE, TARGET, dcen, outer_rotation=SET_POINT)
    radii = [b["mag_layer_radii_m"][0], r2]
    ang = nm.field_angle(nm.make_bars(b, radii=radii, outer_rotation=SET_POINT).field(np.zeros((1, 3)))[0])
    su = cm.Setup(b_mc, cube_pol=CUBE_POL, field_angle=ang)
    mag = mc.Magnet(b_mc, su, CHI[MC_CHI], COARSE, BUILD_HIGH, outer_rotation=SET_POINT, radii=radii)
    mag.set_defect(*B_GRIDS, cache=OUT)
    log("magnet B ready; outer radius", round(r2 * 1e3, 4), "mm; field turned by", round(math.degrees(ang), 3), "degree")
    return su, mag, r2, ang


def job_extra(tag, magnets):
    mag = magnets[tag]()
    return [tag, mag.nominal.cen.round(10).tolist(), mag.nominal.rot.round(10).tolist()]


def ledger():
    """mc/INPUTS.json: for every signature found in the chunk files, what it stands for."""
    f = mc.MC_DIR / "INPUTS.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def ledger_add(sig, doc):
    led = ledger()
    if led.get(sig) != doc:
        led[sig] = doc
        mc.MC_DIR.mkdir(parents=True, exist_ok=True)
        (mc.MC_DIR / "INPUTS.json").write_text(json.dumps(led, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def differences(then, now, path=""):
    """Leaves that differ between two signed-input documents: {path: [then, now]}."""
    if isinstance(then, dict) and isinstance(now, dict):
        out = {}
        for k in sorted(set(then) | set(now)):
            out.update(differences(then.get(k), now.get(k), f"{path}.{k}" if path else k))
        return out
    return {} if then == now else {path: [then, now]}


KEPT = {}            # chunks used although computed for other values of the basis: file name -> differences


def chunk_signature(path, extra, script="mc.py", keepable=True):
    """(signature, usable): the signature under which the chunk file may be used (the present one, or the one in
    the file when --keep-chunks allows it), and whether the file can be used; if not, the chunk is to be computed
    under the present signature.  Stops the run when a chunk on disk was computed for something else and no
    option says what to do with it.  keepable False: with --keep-chunks this chunk is computed anew instead."""
    sig = signature(extra, script)
    if not path.exists():
        return sig, False
    try:
        have = json.loads(path.read_text(encoding="utf-8")).get("signature")
    except ValueError:
        return sig, False
    if have == sig:
        return sig, True
    if script == "mc.py" and have == first_signature(extra):       # written by the first version of this script for these very inputs
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace(f'"signature": "{have}"', f'"signature": "{sig}"', 1), encoding="utf-8", newline="\n")
        log("chunk", path.name, "signed anew (same inputs, signature of the first version of this script)")
        return sig, True
    if args.quick or args.recompute_chunks:
        return sig, False
    then = ledger().get(have)
    diff = differences(then, signed_inputs(extra, script)) if then else None
    from_basis = [k for k in diff or {} if k.startswith("basis_values.") or k in ("target_T", "set_point_rad")]
    only_basis = bool(from_basis) and all(k in from_basis or k == "extra" for k in diff)        # extra: the nominal bars, which follow from the basis
    if args.keep_chunks and only_basis:
        if not keepable:
            return sig, False
        KEPT[path.name] = diff
        return have, True
    what = (json.dumps({k: (v if k != "extra" else "the nominal bars differ") for k, v in diff.items()}, indent=1) if diff
            else "(its signature is not in mc/INPUTS.json, so the difference cannot be named)")
    raise SystemExit(f"The Monte Carlo chunk {path.relative_to(HERE).as_posix()} was computed for other inputs than the present ones:\n{what}\n"
                     "Nothing was recomputed or overwritten.  Run again with --recompute-chunks to rebuild the chunks "
                     "(about 80 minutes of four-thread time for all 900 builds)"
                     + (", or with --keep-chunks to use them as they are (only values of the design basis differ; the record will say so)." if only_basis else
                        "; --keep-chunks does not apply, because settings or code differ."))


def run_jobs(jobs, magnets):
    for tag, tier, chunk, n, variants, keep in jobs:
        mag = magnets[tag]()
        extra = job_extra(tag, magnets)
        p = mc.chunk_path(tag, tier, chunk)
        sig, reuse = chunk_signature(p, extra)
        if not reuse:
            mc.run_chunk(mag, tag, tier, chunk, n, SEED, sig, ASSEMBLY, variants=variants, keep_fields=keep)
        if sig == signature(extra):
            ledger_add(sig, signed_inputs(extra))
        log("chunk", p.name, ("reused" if p.name not in KEPT else "kept as it is") if reuse else "done")


_b_cache = {}


def get_b():
    if "b" not in _b_cache:
        _b_cache["b"] = prepare_b()
    return _b_cache["b"]


MAGNETS = {"A": lambda: mag_a, "B": lambda: get_b()[1]}

if args.stage == "mc":
    prepare_a()
    lo, hi = (int(x) for x in args.jobs.split(":")) if args.jobs else (0, len(JOBS))
    run_jobs(JOBS[lo:hi], MAGNETS)
    log("Monte Carlo chunks", lo, "to", hi - 1, "are on disk")
    sys.exit(0)

# =================================================================== the full study
rec = Record("S15", "Maser magnet XA as built and shimmed", __file__, quick=args.quick, seed=SEED)
RECORD = "out/quick/results.json" if args.quick else "results.json"


def stop_unless_validated(where):
    """A failed solver check ends the run here, with the record of the checks written: nothing that depends on
    the solver is computed with a solver that is not validated."""
    if rec.status() == "solver not validated":
        failed = [v["name"] for v in rec.data["validation"] if not v["passed"]]
        rec.note(f"The run stopped after {where}: a solver check failed, so nothing that depends on it was computed. Failed: " + "; ".join(failed))
        rec.write(RECORD)
        sys.exit(1)


rec.input("recoil susceptibility along / across the easy axis, two models", CHI,
          "maser_magnet.md conclusion 3 and _verify_magnet_system.md 4.3: mu_r 1.05 isotropic, or 1.05 along and 1.15 across (L via the memos)")
rec.input("model used in the Monte Carlo", MC_CHI, "the less favourable of the two")
rec.input("density of Sm2Co17 (kg/m3)", DENSITY, "Arnold RECOMA catalogue as read by the magnet memo (L via the memo)")
rec.input("polarisation of a shim cube (T)", CUBE_POL, "maser_magnet.md 4.4: NdFeB cube of 1 mm, 1.30 T (L via the memo)")
rec.input("bar tolerances, 1 sigma, three tiers", mc.TIERS, "maser_magnet.md 4.2; the +- limits of REQ-MAG-003 are read as 2 sigma")
rec.input("assembly tolerances, 1 sigma", ASSEMBLY,
          "size and gap: half the +- limits of REQ-MAG-001; pocket angle 0.2 degree and twist of the half-stacks 0.05 degree: engineering estimates")
rec.input("registration of the half-stacks as assembled, 1 sigma per axis",
          dict(tilt_rad=b["mag_registration_tilt_max_rad"] / 2, offset_m=b["mag_registration_offset_max_m"] / 2), "half the limits of REQ-MAG-007")
rec.input("shim coil geometry", su_a.coil, "maser_magnet.md 4.4: 16 radial loops and 2 axial loops, 20 turns of 0.2 mm wire (M of the memo)")
rec.input("commissioning procedure, defaults", {k: v for k, v in cm.DEFAULTS.items()},
          "this study: cube direction 2 degree and place 50 um, width noise 2 % of a spectrum, Lorentzian width known to 5 %, cube price 1 uT (E)")
rec.input("set point of the rotation trim for case B (rad)", SET_POINT, "mag_trim_set_point_rad where the basis holds it, otherwise _verify_basis_maser.md C5 (10 degrees)")
rec.input("keys of the design basis that a build of the Monte Carlo reads", b_mc, "design_basis.yaml; their values sign the chunk files (mc/INPUTS.json)")
rec.input("14N hyperfine splitting (Hz)", cm.A14_HZ, "Felton 2009 as used by the gain-medium memo (L via the memo)")

# ------------------------------------------------------------------ 1 solver checks
rng = np.random.default_rng(SEED)
rigid = nm.make_bars(b, pol=J_RIGID)
perm = nm.make_bars(b)                                              # the same bars with the remanence itself
tol_spec = mc.tolerances(b_mc, "specified", ASSEMBLY)

import magpylib as magpy  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

test_bars, _ = xa.as_built(rigid, rng, tol_spec)
pts = np.vstack([rng.uniform(-2e-3, 2e-3, (150, 3)), test_bars.cen[:6] + 1e-4, rng.uniform(-40e-3, 40e-3, (150, 3))])
col = magpy.Collection(*[magpy.magnet.Cuboid(polarization=tuple(test_bars.jloc[k]), dimension=tuple(2 * test_bars.half[k]), position=tuple(test_bars.cen[k]),
                                             orientation=Rotation.from_matrix(test_bars.rot[k])) for k in range(len(test_bars))])
b_centre = float(np.linalg.norm(rigid.field(np.zeros((1, 3)))))
rec.validate("field of 60 rigid bars with drawn errors against magpylib, largest difference over the centre field (306 points inside and outside the bars)",
             float(np.abs(test_bars.field(pts) - col.getB(pts)).max() / b_centre), 0.0, 1e-5, "magpylib " + magpy.__version__, relative=False)
v0 = design_number(None, "REQ-TWN-006", r"gives ([\d.]+) mT", scale=1e-3)       # written in the requirement in both issues of the basis
vt = design_number("twn_magnet_field_tolerance_T", "REQ-TWN-006", r"mT \+- ([\d.]+) mT", scale=1e-3)
rec.validate("centre field of XA from the dimensions of the basis, rigid bars (T)", b_centre, v0, vt,
             "_verify_magnet_system.md row 3 (452.105 mT), REQ-TWN-006", relative=False)
cube_pts = nm.cube_points()
for (name, chi), expect in zip(CHI.items(), b["mag_spread_nominal_permeable_T"]):
    if args.quick and name != "isotropic":
        continue
    cells, terms = xa.induced(rigid, (8, 24), chi, orders=1, graded=False)
    val = nm.spread(rigid.field(cube_pts) + xa.cells_field(cube_pts, rigid, cells, terms[0]))
    rec.validate(f"spread of the perfect magnet with permeable bars, {name}, on the verifier's grid (8 x 8 x 24 uniform cells, first order, 2 mm cube) (T)",
                 val, expect, 0.15, "_verify_magnet_system.md 4.3 and mag_spread_nominal_permeable_T")
log("verifier grid reproduced")
# closed forms with permeability
one = xa.Bars([[0, 0, 0]], [np.eye(3)], [[5e-3] * 3], [[1.0, 0, 0]], [True], [0])
cells, terms = xa.induced(one, (6, 6), (0.05, 0.05), orders=1)
vol = np.prod(cells[2], axis=1)
rec.validate("cube with susceptibility 0.05: mean polarisation at first order against 1 - chi/3 (exact by symmetry)",
             float(1 + (terms[0][:, 0] * vol).sum() / vol.sum()), 1 - 0.05 / 3, 1e-9, "demagnetising factor 1/3 of a cube")
cells, terms = xa.induced(one, (6, 6), CHI["anisotropic"], orders=1)
rec.validate("the same cube with the anisotropic susceptibility: mean polarisation along the easy axis at first order against 1 - chi_parallel/3",
             float(1 + (terms[0][:, 0] * vol).sum() / vol.sum()), 1 - CHI["anisotropic"][0] / 3, 1e-9,
             "the susceptibility across the easy axis must not enter: the mean field in the cube is along the magnetisation")
ns = 8 if args.quick else 12
ax = (np.arange(ns) + 0.5) / ns * 2 - 1
g = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
g = g[(g**2).sum(axis=1) <= 1.0]
chi_s = CHI["anisotropic"]
jrem = np.tile([1.0, 0.0, 0.0], (len(g), 1))
h_applied = np.array([0.0, 0.3 / xa.MU0, 0.0])
own0, eye1, half_s = np.zeros(len(g), int), np.eye(3)[None], np.full((len(g), 3), 1.0 / ns)
first = xa.MU0 * np.array([chi_s[0], chi_s[1], chi_s[1]]) * ((xa.field(g, g, own0, eye1, half_s, jrem) - jrem) / xa.MU0 + h_applied)
jt = sum(xa.relax(g, own0, eye1, half_s, chi_s, first, orders=14, tol=1e-9))
rec.validate(f"permeable sphere of {len(g)} cells, iterated: polarisation along the easy axis against 1 / (1 + chi/3)",
             float(1 + jt[:, 0].mean()), 1 / (1 + chi_s[0] / 3), 2e-4, "uniformly magnetised sphere, demagnetising factor 1/3")
rec.validate("the same sphere in a transverse field of 0.3 T: induced polarisation against chi B / (1 + chi/3)",
             float(jt[:, 1].mean()), 0.3 * chi_s[1] / (1 + chi_s[1] / 3), 1e-3, "permeable sphere in a uniform field")
lp = magpy.current.Circle(current=20.0, diameter=9e-3)
lp.rotate_from_angax(90, "y")
lp.position = (12.3e-3, 0, 6e-3)
p50 = rng.uniform(-2e-3, 2e-3, (50, 3))
rec.validate("shim loop (360 segments) against magpylib, largest relative difference",
             float(np.abs(cm.loop_field(p50, (12.3e-3, 0, 6e-3), (1, 0, 0), 4.5e-3, turns=20) - lp.getB(p50)).max() / np.abs(lp.getB(p50)).max()),
             0.0, 1e-6, "magpylib current loop", relative=False)
top, bottom = np.flatnonzero(rigid.top), np.flatnonzero(~rigid.top)
f_half, _ = xa.force_torque(rigid, top, bottom)
rec.validate("repulsion of the two half-stacks, surface charge times field (N)", float(f_half[2]), b["mag_half_stack_repulsion_N"], 0.01,
             "_verify_magnet_system.md row 14 (251 N by two methods)")
bar_f, bar_t = [], []
n_in = b["mag_layer_bars_per_half_stack_count"][0]
distinct = [k for k in top if (k if k < n_in else k - n_in) <= (n_in if k < n_in else len(top) - n_in) // 4]     # one quadrant; the rest follows by symmetry
for k in distinct:
    f, t = xa.force_torque(rigid, [k], [j for j in range(len(rigid)) if j != k], pivot=rigid.cen[k])
    bar_f.append(f)
    bar_t.append(t)
bar_f, bar_t = np.array(bar_f), np.array(bar_t)
rec.validate("largest force on one bar (N)", float(np.linalg.norm(bar_f, axis=1).max()), b["mag_bar_force_N"], 0.01, "_verify_magnet_system.md row 14 (28.7 N)")
from scipy.special import erfinv  # noqa: E402

q = math.sqrt(2.0) * erfinv(2.0 * (np.arange(4000) + 0.5) / 4000 - 1.0)
wl = su_a.fwhm_l
wg = 2.0 * math.sqrt(2.0 * math.log(2.0)) * 4.3e-6 * su_a.gamma
rec.validate("width of a Lorentzian line with a Gaussian spread of 4.3 uT against the Voigt width formula",
             float(cm.line_width(q * 4.3e-6 * su_a.gamma, wl, 1e12)[0]), 0.5346 * wl + math.sqrt(0.2166 * wl**2 + wg**2), 1e-3,
             "w = 0.5346 wL + sqrt(0.2166 wL^2 + wG^2), accurate to 0.02 %")
# the error model of a build against the acceptance limits it is meant to draw from (1 sigma = half the limit)
REQ3 = dict(moment=design_number("mag_bar_moment_tolerance_fraction", "REQ-MAG-003", r"moment \+-([\d.]+) %", scale=0.01),
            direction_rad=design_number("mag_bar_direction_tolerance_rad", "REQ-MAG-003", r"direction \+-([\d.]+) degree", scale=math.pi / 180))
drawn = [xa.as_built(mag_a.nominal, np.random.default_rng([SEED, 96, i]), tol_spec) for i in range(100)]
j_nom, v_nom = np.linalg.norm(mag_a.nominal.jloc, axis=1), np.prod(mag_a.nominal.half, axis=1)
d_mom = np.concatenate([np.linalg.norm(bb.jloc, axis=1) * np.prod(bb.half, axis=1) / (j_nom * v_nom) - 1.0 for bb, _ in drawn])
d_dir = np.concatenate([np.arccos(np.clip(bb.jloc[:, 0] / np.linalg.norm(bb.jloc, axis=1), -1.0, 1.0)) for bb, _ in drawn])
rms = lambda x: float(np.sqrt(np.mean(np.square(x))))  # noqa: E731
rec.validate("drawn bars of tier specified: rms error of the moment against half the acceptance limit of REQ-MAG-003", rms(d_mom), REQ3["moment"] / 2, 0.10,
             "100 drawn magnets; the +- limits are read as 2 sigma")
rec.validate("the same: rms angle of the moment from the bar axis against half the limit, both angles together (rad)", rms(d_dir) / math.sqrt(2.0),
             REQ3["direction_rad"] / 2, 0.10, "100 drawn magnets")
rec.validate("the same: rms tilt of the upper half-stack against half the limit of REQ-MAG-007 (rad)", rms([t for _, reg in drawn for t in reg["tilt_rad"]]),
             b["mag_registration_tilt_max_rad"] / 2, 0.20, "100 drawn magnets, two axes")
rec.validate("the same: rms lateral offset of the upper half-stack against half the limit of REQ-MAG-007 (m)", rms([t for _, reg in drawn for t in reg["offset_m"]]),
             b["mag_registration_offset_max_m"] / 2, 0.20, "100 drawn magnets, two axes")
# the voxels of the diamond against its volume in the basis
normal = su_a.frame @ np.array([math.sin(b["diamond_tilt_rad"]), 0.0, math.cos(b["diamond_tilt_rad"])])
in_plane = su_a.frame @ np.array([math.cos(b["diamond_tilt_rad"]), 0.0, -math.sin(b["diamond_tilt_rad"])])
cell = 1.0
for axis in (in_plane, su_a.frame @ np.array([0.0, 1.0, 0.0]), normal):
    u = np.unique(np.round(su_a.slab @ axis, 9))
    cell *= (u[-1] - u[0]) / (len(u) - 1)
rec.validate("volume of the diamond voxels (number times cell volume from their positions) against the basis (m3)", su_a.n_slab * cell, b["diamond_volume_m3"], 0.05,
             "diamond_volume_m3; the 13 x 13 grid cuts the ellipse in steps and holds 3.2 % more than the ellipse")
log("solver checks done")
stop_unless_validated("the solver checks")

# ------------------------------------------------------------------ 2 nominal magnet with permeable bars
ana = np.vstack([np.zeros((1, 3)), cube_pts, su_a.slab])
i_cube, i_slab = slice(1, 1 + len(cube_pts)), slice(1 + len(cube_pts), None)
nominal = {}
best = {}                  # per model: best field at the analysis points
h_work = {}
for name, chi in CHI.items():
    series = nm.first_order_series(perm, chi, O1_GRIDS, ana)
    tab = [dict(grid=list(gr), cells_per_bar=gr[0] * gr[0] * gr[1], b0_T=float(np.linalg.norm(f[0])), spread_cube_T=nm.spread(f[i_cube]),
                spread_slab_T=nm.spread(f[i_slab])) for gr, f in zip(O1_GRIDS, series)]
    n3 = [gr[0] for gr in O1_GRIDS[-3:]]
    ext_slab, p_slab = nm.richardson(n3, [t["spread_slab_T"] for t in tab[-3:]])
    ext_cube, p_cube = nm.richardson(n3, [t["spread_cube_T"] for t in tab[-3:]])
    high = []
    for gr in HIGH_GRIDS:
        f1, fall, n_ord, terms, cells = nm.higher_orders(perm, chi, gr, ana)
        high.append(dict(grid=list(gr), orders=n_ord, delta_b0_T=float(np.linalg.norm(fall[0]) - np.linalg.norm(f1[0])),
                         delta_spread_cube_T=nm.spread(fall[i_cube]) - nm.spread(f1[i_cube]), delta_spread_slab_T=nm.spread(fall[i_slab]) - nm.spread(f1[i_slab]),
                         last_term_T=float(np.abs(terms[-1]).max())))
        ho_field = fall - f1
    h_par = sum(terms)[:, 0] / (xa.MU0 * chi[0])
    h_work[name] = dict(min_A_per_m=float(h_par.min()), mean_A_per_m=float(h_par.mean()),
                        fraction_of_volume_below_minus_700kA_per_m=float(np.prod(cells[2], axis=1)[h_par < -7e5].sum() / np.prod(cells[2], axis=1).sum()))
    tot = series[-1] + ho_field
    best[name] = tot
    d_hi = [h["delta_spread_slab_T"] for h in high]
    unc = abs(ext_slab - tab[-1]["spread_slab_T"]) + (abs(d_hi[-1] - d_hi[-2]) if len(d_hi) > 1 else abs(d_hi[-1]) * 0.2)
    nominal[name] = dict(first_order=tab, first_order_extrapolated_spread_slab_T=ext_slab, first_order_extrapolated_spread_cube_T=ext_cube,
                         convergence_order_slab=p_slab, convergence_order_cube=p_cube, higher_orders=high,
                         b0_T=float(np.linalg.norm(tot[0])), spread_cube_T=nm.spread(tot[i_cube]) + (ext_cube - tab[-1]["spread_cube_T"]),
                         spread_slab_T=nm.spread(tot[i_slab]) + (ext_slab - tab[-1]["spread_slab_T"]), spread_slab_uncertainty_T=unc,
                         field_change_from_permeability=float(np.linalg.norm(tot[0]) / np.linalg.norm(perm.field(np.zeros((1, 3)))) - 1))
    log("nominal", name, "B0", round(nominal[name]["b0_T"] * 1e3, 3), "mT; spread cube", round(nominal[name]["spread_cube_T"] * 1e6, 2), "slab",
        round(nominal[name]["spread_slab_T"] * 1e6, 2), "uT; orders", [h["orders"] for h in high])
    if name == MC_CHI:                       # the defect map of the Monte Carlo model, from the same solution
        sol_a = mc.Solution(perm, chi, DEFECT_FINE, HIGH_GRIDS[-1], high_solution=(cells, terms))
        prepare_a(solution=sol_a)
rigid_f = rigid.field(ana)
rigid_stats = dict(b0_T=float(np.linalg.norm(rigid_f[0])), spread_cube_T=nm.spread(rigid_f[i_cube]), spread_slab_T=nm.spread(rigid_f[i_slab]))

# rigid field inside the bars on a fine grid (the extreme grows towards faces and edges)
cells_f, _, half_f = xa.subdivide(rigid, 12, 8)
own_f = np.repeat(np.arange(len(rigid)), 12 * 12 * 8)
h_rigid = np.einsum("ni,ni->n", (rigid.field(cells_f) - rigid.j_lab()[own_f]) / xa.MU0, rigid.rot[own_f][:, :, 0])
env = nm.envelope(perm, DENSITY)
web0 = nm.webs(perm)

# re-cut of the outer radius: both models, three remanences, both set points
br_lo = design_number("mag_remanence_range_T", "REQ-MAG-002", r"Br ([\d.]+) to", index=0)
br_hi = design_number("mag_remanence_range_T", "REQ-MAG-002", r"Br [\d.]+ to ([\d.]+) T", index=1)
recut = {}
r2_nom = b["mag_layer_radii_m"][1]
for name, chi in CHI.items():
    coarse0 = nm.coarse_field(perm, chi, TUNE_GRID, np.zeros((1, 3)))[0]
    dcen = best[name][0] - coarse0
    for case, rot in (("A, as listed (0 degree)", 0.0), ("B, set point 10 degree", SET_POINT)):
        for br in (br_lo, J_REM, br_hi):
            r = nm.recut_radius(b, chi, TUNE_GRID, TARGET, dcen, scale=br / J_REM, outer_rotation=rot)
            recut[f"{name}; {case}; Br {br:.3f} T"] = dict(outer_radius_m=r, change_m=r - r2_nom)
    h = 0.1e-3
    fp = [float(np.linalg.norm(nm.coarse_field(nm.make_bars(b, radii=[b["mag_layer_radii_m"][0], r2_nom + s * h]), chi, TUNE_GRID, np.zeros((1, 3)))[0])) for s in (1, -1)]
    recut[f"{name}; sensitivity_T_per_m"] = (fp[0] - fp[1]) / (2 * h)
largest_cut = -min(v["change_m"] for v in recut.values() if isinstance(v, dict))
largest_growth = max(v["change_m"] for v in recut.values() if isinstance(v, dict))
web_cut = nm.webs(nm.make_bars(b, radii=[b["mag_layer_radii_m"][0], r2_nom - largest_cut], outer_rotation=SET_POINT))
log("re-cut done: largest cut", round(largest_cut * 1e3, 3), "mm, largest growth", round(largest_growth * 1e3, 3), "mm")

# re-tune of gap, outer radius and angle modulation (model of the Monte Carlo, checked with the best model)
tune, tuned_bars = nm.retune(b, CHI[MC_CHI], TUNE_GRID, TARGET, su_a.slab,
                             best[MC_CHI][i_slab] - nm.coarse_field(perm, CHI[MC_CHI], TUNE_GRID, su_a.slab))
sol_t = mc.Solution(tuned_bars, CHI[MC_CHI], DEFECT_FINE, HIGH_GRIDS[-1])
f_t = sol_t.field(np.vstack([np.zeros((1, 3)), su_a.slab]))
tune.update(check_b0_T=float(np.linalg.norm(f_t[0])), check_spread_slab_T=nm.spread(f_t[1:]), envelope=nm.envelope(tuned_bars, DENSITY), webs_m=nm.webs(tuned_bars))
# the same re-tune for the isotropic model shows how much the tuned dimensions depend on the susceptibility
tune_iso, _ = nm.retune(b, CHI["isotropic"], TUNE_GRID, TARGET, su_a.slab,
                        best["isotropic"][i_slab] - nm.coarse_field(perm, CHI["isotropic"], TUNE_GRID, su_a.slab))
cross = nm.coarse_field(tuned_bars, CHI["isotropic"], TUNE_GRID, su_a.slab) + best["isotropic"][i_slab] - nm.coarse_field(perm, CHI["isotropic"], TUNE_GRID, su_a.slab)
tune["spread_if_the_bars_are_isotropic_T"] = nm.spread(cross)
log("re-tune", {k: v for k, v in tune.items() if not isinstance(v, dict)})

# ------------------------------------------------------------------ 3 rotation trim of the outer layer
scan_rigid = nm.rotation_scan(b, ANGLES, su_a.slab, pol=J_RIGID)
scan_perm = nm.rotation_scan(b, ANGLES, su_a.slab, chi=CHI[MC_CHI], grid=TUNE_GRID)


def drop(scan, a):
    return float(np.interp(a, [s["rotation_rad"] for s in scan], [s["b0_T"] for s in scan]) - scan[0]["b0_T"])


trim = {}
for label, scan in (("rigid", scan_rigid), ("permeable", scan_perm)):
    up = -drop(scan, SET_POINT)
    down = drop(scan, SET_POINT) - drop(scan, TRIM_MAX)
    ang = np.linspace(0, TRIM_MAX, 3001)
    dr = np.array([drop(scan, a) for a in ang])
    ok = (-dr >= b["lock_mechanical_trim_T"][1]) & (dr - dr[-1] >= -b["lock_mechanical_trim_T"][0])
    trim[label] = dict(up_from_set_point_T=up, down_from_set_point_T=down, drop_at_full_rotation_T=-drop(scan, TRIM_MAX),
                       set_point_window_rad=[float(ang[ok].min()), float(ang[ok].max())] if ok.any() else None,
                       field_turn_per_rotation=float((scan[-1]["field_angle_rad"] - scan[0]["field_angle_rad"]) / (scan[-1]["rotation_rad"] - scan[0]["rotation_rad"])))
su_b, mag_b, r2_b, ang_b = get_b()
f_b = mag_b.model_field(mag_b.nominal, su_b.slab) + mag_b.defect[:su_b.n_slab]
case_b = dict(outer_radius_m=r2_b, field_angle_rad=ang_b, spread_slab_T=nm.spread(f_b), b0_T=float(np.linalg.norm(f_b.mean(axis=0))),
              envelope=nm.envelope(mag_b.nominal, DENSITY), webs_m=nm.webs(mag_b.nominal))
log("trim", trim["permeable"])

# ------------------------------------------------------------------ 4 the Monte Carlo model against a direct fine solve
check = []
for i in range(N_CHECK):
    bars_i, _ = xa.as_built(mag_a.nominal, np.random.default_rng([SEED, 99, i]), tol_spec)
    model = mag_a.model_field(bars_i, su_a.slab) + mag_a.defect[:su_a.n_slab]
    direct = mc.Solution(bars_i, CHI[MC_CHI], *CHECK_GRIDS).field(su_a.slab)
    dm, dd = np.linalg.norm(model, axis=1), np.linalg.norm(direct, axis=1)
    diff = float(np.std((dm - dm.mean()) - (dd - dd.mean())))
    check.append(dict(spread_model_T=float(dm.std()), spread_direct_T=float(dd.std()), rms_difference_of_maps_T=diff,
                      difference_over_spread=diff / float(dd.std()), mean_difference_T=float(dm.mean() - dd.mean())))
rec.validate(f"Monte Carlo field model (iterated on coarse cells per build, plus the fixed fine map) against a direct fine solve of {N_CHECK} drawn builds: "
             "largest rms difference of the field maps over the diamond, as a fraction of the spread of the build",
             max(c["difference_over_spread"] for c in check), 0.0, 0.02,
             f"first order on {CHECK_GRIDS[0]} cells and higher orders on {CHECK_GRIDS[1]} cells, solved for the drawn bars", relative=False)
# the procedure without measurement errors against what bounded least squares reaches on the true field
bars_i, _ = xa.as_built(mag_a.nominal, np.random.default_rng([SEED, 98]), tol_spec)
bs, bm, gm = mag_a.build_field(bars_i)
clean = cm.commission(su_a, bs, bm, gm, np.random.default_rng([SEED, 97]), width_noise=0.0, width_lorentz_error=0.0)
rec.validate("coil stage from line widths without noise against bounded least squares on the true field (spread after the coils, ratio)",
             clean["final"] / clean["ideal_coils"], 1.0, 0.10, "bounded least squares with the same power term")
from scipy.optimize import lsq_linear  # noqa: E402

a8 = (su_a.mode_resp @ su_a.e_b0).T
mag_tray = np.linalg.norm(clean["fields"]["after_tray"], axis=1)
lam_r = cm.DEFAULTS["power_price"] * su_a.r_mode * su_a.n_slab
i_ideal = lsq_linear(np.vstack([a8 - a8.mean(axis=0), np.diag(np.sqrt(lam_r))]), np.concatenate([-(mag_tray - mag_tray.mean()), np.zeros(len(lam_r))]),
                     bounds=(-su_a.i_max, su_a.i_max), method="bvls").x
p_ideal = float(np.sum(i_ideal**2 * su_a.r_mode))
rec.validate("the same build: coil power set from the line widths against the power of the bounded least-squares currents (W)", clean["coil_power"], p_ideal, 0.60,
             "bounded least squares with the same power term; three passes of the procedure do not converge fully (about a quarter more power), "
             "while a gradient estimate wrong by a factor two gives more than twice the power")
# the map of the first pass: its noise and the position error of the probe must reach the prediction over the diamond
# as the linear fit says they do
g_fit = su_a.h_slab @ np.linalg.pinv(su_a.h_map)
g_fit = g_fit - g_fit.mean(axis=0)
grad_mag = np.linalg.norm(np.einsum("mi,mij->mj", bm / np.linalg.norm(bm, axis=1)[:, None], gm), axis=1)        # |grad |B|| at the map points


def fit_error(k, **ov):
    return cm.commission(su_a, bs, bm, gm, np.random.default_rng([SEED, 95, k]), passes=1, use_coils=False, **ov)["map_fit_error"][0]


N_FIT = 2 if args.quick else 4
e0 = fit_error(0, map_noise=0.0, map_position=0.0)
for label, ov, expect in (("noise of 5 uT per point", dict(map_noise=5e-6, map_position=0.0), 5e-6 * math.sqrt(np.mean(np.sum(g_fit**2, axis=1)))),
                          ("a position error of 200 um per axis", dict(map_noise=0.0, map_position=200e-6),
                           200e-6 * math.sqrt(np.mean(np.sum(g_fit**2 * grad_mag[None, :] ** 2, axis=1))))):
    got = math.sqrt(max(np.mean([fit_error(1 + k, **ov) ** 2 for k in range(N_FIT)]) - e0**2, 0.0))
    rec.validate(f"error of the predicted field over the diamond from a map with {label}, against the propagation through the linear fit (T rms, {N_FIT} maps)",
                 got, float(expect), 0.35, "closed form: the fit is linear in the map values; about 25 fitted terms, so one map scatters by 14 %")
mag_true = np.linalg.norm(bs, axis=1)
fit = su_a.h_slab @ (np.linalg.pinv(su_a.h_map) @ np.linalg.norm(bm, axis=1))
rec.validate("harmonic polynomial fitted to a noise-free map of one build against the true field on the diamond, rms (T)",
             float(np.std((fit - fit.mean()) - (mag_true - mag_true.mean()))), 0.0, 1e-7, "true field of the build", relative=False)
log("model checks done", check)
stop_unless_validated("the checks of the Monte Carlo model and of the procedure")

# ------------------------------------------------------------------ 5 Monte Carlo
def chunk_ready(job):
    tag, tier, chunk = job[:3]
    p = mc.chunk_path(tag, tier, chunk)
    try:
        return p.exists() and json.loads(p.read_text(encoding="utf-8")).get("signature") == signature(job_extra(tag, MAGNETS))
    except ValueError:
        return False


deadline = time.time() + args.wait
while time.time() < deadline and not all(chunk_ready(j) for j in JOBS):
    time.sleep(30)
run_jobs(JOBS, MAGNETS)


def yield_key(lim):
    return f"yield_{lim * 1e6:g}uT"


def stats(x, limits=LIMITS):
    """Statistics of a list of spreads; the yields are counted at the limits of the design basis (after
    shimming, goal, largest allowed)."""
    x = np.asarray(x, float)
    d = dict(n=int(len(x)), median=float(np.median(x)), p90=float(np.percentile(x, 90)), p99=float(np.percentile(x, 99)), max=float(x.max()))
    for lim in limits:
        d[yield_key(lim)] = float(np.mean(x <= lim))
    return d


def collect(tag, tier):
    chunks = [c for t, ti, c, *_ in JOBS if t == tag and ti == tier]
    builds, found, seconds, machines = [], [], 0.0, set()
    for c in chunks:                              # every chunk under the signature it may be used with (see chunk_signature)
        sig, ok = chunk_signature(mc.chunk_path(tag, tier, c), job_extra(tag, MAGNETS))
        bl, fd, sec, mach = mc.load_chunks(tag, tier, [c], sig) if ok else ([], [], 0.0, [])
        builds += bl
        found += fd
        seconds += sec
        machines |= set(mach)
    if len(found) != len(chunks):
        raise SystemExit(f"Monte Carlo chunks missing for {tag} {tier}: have {found}, need {chunks}")
    return builds, seconds, sorted(machines)


mc_out, mc_seconds, mc_machines = {}, 0.0, set()
raw = {}
for tag, tier in dict.fromkeys((t, ti) for t, ti, *_ in JOBS):
    builds, seconds, machines = collect(tag, tier)
    mc_seconds += seconds
    mc_machines |= set(machines)
    raw[(tag, tier)] = builds
    base = [x["base"] for x in builds]
    npass = len(base[0]["after_pass"])
    d = dict(builds=len(builds), as_built=stats([x["as_built"] for x in base]),
             after_tray_pass=[stats([x["after_pass"][p] for x in base]) for p in range(npass)],
             after_tray=stats([x["after_tray"] for x in base]), after_coils=stats([x["final"] for x in base]),
             after_ideal_coils=stats([x["ideal_coils"] for x in base]), after_registration_move_at_the_limits=stats([x["after_drift"] for x in base]),
             map_fit_error_T=[float(np.median([x["map_fit_error"][p] for x in base])) for p in range(npass)],
             cubes=dict(median=float(np.median([x["cubes"] for x in base])), p90=float(np.percentile([x["cubes"] for x in base], 90)), max=int(max(x["cubes"] for x in base)),
                        builds_with_a_full_site=float(np.mean([x["cubes_max_site"] >= su_a.per_site for x in base])),
                        sites_used_median=float(np.median([x["sites_used"] for x in base]))),
             coil_power_W=dict(median=float(np.median([x["coil_power"] for x in base])), p90=float(np.percentile([x["coil_power"] for x in base], 90)),
                               max=float(max(x["coil_power"] for x in base))),
             builds_with_a_coil_mode_at_its_limit=float(np.mean([x["coils_at_limit"] > 0 for x in base])),
             line_width_after_coils_Hz=dict(median=float(np.median([x["final_width_hz"] for x in base])), p90=float(np.percentile([x["final_width_hz"] for x in base], 90))),
             b0_T=dict(mean=float(np.mean([x["b0_T"] for x in builds])), sigma=float(np.std([x["b0_T"] for x in builds])),
                       min=float(min(x["b0_T"] for x in builds)), max=float(max(x["b0_T"] for x in builds))),
             direction_error_deg=dict(median=float(np.median([x["direction_error_deg"] for x in builds])), p95=float(np.percentile([x["direction_error_deg"] for x in builds], 95))),
             spectra_per_cycle=int(base[0]["spectra"]))
    var = [x["variants"] for x in builds if "variants" in x]
    if var:
        d["what_breaks"] = dict(builds=len(var))
        for vname in var[0]:
            v = dict(after_tray=stats([x[vname]["after_tray"] for x in var]), after_coils=stats([x[vname]["final"] for x in var]),
                     cubes_median=float(np.median([x[vname]["cubes"] for x in var])), coil_power_median_W=float(np.median([x[vname]["coil_power"] for x in var])))
            if "after_drift" in var[0][vname]:
                v["after_registration_move"] = stats([x[vname]["after_drift"] for x in var])
                v["after_registration_move_and_one_coil_pass"] = stats([x[vname]["after_drift_reshim"] for x in var])
            d["what_breaks"][vname] = v
        d["what_breaks"]["baseline_same_builds"] = dict(after_tray=stats([x["base"]["after_tray"] for x in builds if "variants" in x]),
                                                        after_coils=stats([x["base"]["final"] for x in builds if "variants" in x]))
    mc_out[f"{tag}_{tier}"] = d
    log("Monte Carlo", tag, tier, len(builds), "builds: as built", round(d["as_built"]["median"] * 1e6, 1), "after tray", round(d["after_tray"]["median"] * 1e6, 2),
        "after coils median", round(d["after_coils"]["median"] * 1e6, 2), "p90", round(d["after_coils"]["p90"] * 1e6, 2), "uT")
main = mc_out["A_specified"]
if not args.quick:
    for tier, expect in zip(("selected", "specified", "catalogue"), b["mag_spread_as_built_median_T"]):
        rec.validate(f"as-built spread of tier {tier}, median of {mc_out['A_' + tier]['builds']} builds, against the Monte Carlo of the magnet memo (T)",
                     mc_out["A_" + tier]["as_built"]["median"], expect, 0.25, "mag_spread_as_built_median_T (rigid bars, other error model in detail)")

# ------------------------------------------------------------------ 5b the diamond off the frame of the map
N_OFF = 1 if args.quick else 48
offsets = {k: off.OFFSETS[k] for k in (("none", "0.5 mm along B0") if args.quick else off.OFFSETS)}
off_path = mc.MC_DIR / "A_specified_offset.json"
off_extra = [job_extra("A", MAGNETS), N_OFF, {k: list(v) for k, v in offsets.items()}]
off_sig, have = chunk_signature(off_path, off_extra, script="offset.py", keepable=False)       # cheap, and the check of kept chunks needs it fresh
if not have:
    doc = off.run(mag_a, sol_a, offsets, tol_spec, SEED, N_OFF, off_sig)
    off_path.write_text(json.dumps(doc, indent=0) + "\n", encoding="utf-8", newline="\n")
    log("diamond off the map frame:", N_OFF, "paired builds in", doc["seconds"], "s")
ledger_add(off_sig, signed_inputs(off_extra, script="offset.py"))
off_doc = json.loads(off_path.read_text(encoding="utf-8"))
same = raw[("A", "specified")][:N_OFF]
if not KEPT:
    rec.validate("builds with the diamond displaced by nothing against the same builds of the Monte Carlo chunk: spread after tray and coils, largest relative difference",
                 max(abs(r["none"]["final"] / x["base"]["final"] - 1.0) for r, x in zip(off_doc["builds"], same)), 0.0, 1e-6,
                 "same bars and same random streams, field solved at other points in the same call", relative=False)
off_out = dict(builds=len(off_doc["builds"]), offsets_m=off_doc["offsets_m"], machine=off_doc["machine"], seconds=off_doc["seconds"])
for name in off_doc["offsets_m"]:
    rows = [r[name] for r in off_doc["builds"]]
    off_out[name] = dict(after_tray=stats([r["after_tray"] for r in rows]), after_coils=stats([r["final"] for r in rows]),
                         after_ideal_coils=stats([r["ideal_coils"] for r in rows]), cubes_median=float(np.median([r["cubes"] for r in rows])),
                         coil_power_median_W=float(np.median([r["coil_power"] for r in rows])))
log("diamond off the map frame", {k: [round(v["after_coils"]["median"] * 1e6, 2), round(v["after_coils"]["p90"] * 1e6, 2)] for k, v in off_out.items() if isinstance(v, dict) and "after_coils" in v})

# ------------------------------------------------------------------ 5c chunks kept although the basis changed
if KEPT:
    diff = {}
    for d in KEPT.values():
        diff.update({k: v for k, v in d.items() if k != "extra"})
    # the builds above (diamond displaced by nothing) are the first builds of chunk A_specified_000 rebuilt with the present basis
    pair = [dict(as_built_then=x["base"]["as_built"], as_built_now=r["none"]["as_built"], final_then=x["base"]["final"], final_now=r["none"]["final"])
            for r, x in zip(off_doc["builds"], same)]
    rec.validate(f"Monte Carlo chunks kept from other values of the design basis: as-built spread of {len(pair)} builds rebuilt with the present values against the chunk, "
                 "largest relative difference", max(abs(q["as_built_now"] / q["as_built_then"] - 1.0) for q in pair), 0.0, 0.01,
                 "the same bars and random streams; a larger difference means the chunks must be recomputed (--recompute-chunks)", relative=False)
    rec.input("Monte Carlo chunks kept although values of the design basis changed since they were computed: [then, now]", diff,
              "--keep-chunks; mc/INPUTS.json holds what the chunks were computed for")
    rec.output("kept_chunks", dict(files=sorted(KEPT), differences=diff, paired_builds=len(pair),
                                   as_built_largest_relative_difference=max(abs(q["as_built_now"] / q["as_built_then"] - 1.0) for q in pair),
                                   after_coils_then_T=stats([q["final_then"] for q in pair]), after_coils_now_T=stats([q["final_now"] for q in pair])))
    rec.note("The statistics of the Monte Carlo come from chunks computed for the values of the design basis listed under inputs (--keep-chunks), not for the present ones; "
             "everything else in this record is computed for the present basis. outputs.kept_chunks shows on paired builds what the difference does.")
    stop_unless_validated("the check of the kept chunks")

# ------------------------------------------------------------------ 6 requirements
uT = 1e-6
lim_shim = b["shim_spread_after_shimming_max_T"]
rec.require("REQ-MAG-001", "centre field of the listed geometry with the design polarisation (rigid-bar model of the basis)", b_centre, "T",
            limit=(v0 - vt, v0 + vt), comparison="within", note="with permeable bars of the same remanence the listed geometry gives "
            f"{nominal['isotropic']['b0_T'] * 1e3:.2f} mT (isotropic) or {nominal['anisotropic']['b0_T'] * 1e3:.2f} mT (anisotropic)")
worst_h = min(h["min_A_per_m"] for h in h_work.values())
rec.require("REQ-MAG-002", "largest field against the magnetisation inside a bar, permeable solution on the cell grid", -worst_h, "A/m",
            limit=b["mag_coercivity_min_A_per_m"], comparison="<=",
            note=f"rigid bars on a finer grid (outermost cell centres {b['mag_bar_m'][0] * (1 - math.cos(math.pi / 12)) / 4 * 1e3:.2f} mm from the faces): "
                 f"{-h_rigid.min() / 1e3:.0f} kA/m; the value grows towards faces and edges; "
                 "the knee of the demagnetisation curve was not read, so the comparison is with HcJ")
rec.require("REQ-MAG-003", "spread after commissioning with bars at this acceptance, 90th percentile", main["after_coils"]["p90"], "T",
            limit=b["maser_field_spread_rms_max_T"], comparison="<=",
            note=f"as built the median spread is {main['as_built']['median'] / uT:.0f} uT (basis: {b['mag_spread_as_built_median_T'][1] / uT:.0f} uT) and no build meets 10 uT without the shim")
avail = design_number("mag_outer_radius_available_m", "REQ-MAG-004", r"([\d.]+) mm available", scale=1e-3)
rec.require("REQ-MAG-004", "largest reduction of the outer radius needed for 452.10 mT (remanence band, both susceptibility models, both set points)",
            largest_cut, "m", limit=avail, comparison="<=",
            note=f"largest increase needed {largest_growth * 1e3:.2f} mm; wall between outer pockets after the largest cut {web_cut['outer_outer'] * 1e3:.2f} mm")
rec.require("REQ-MAG-004", "sensitivity of the centre field to the outer radius, permeable bars", recut[f"{MC_CHI}; sensitivity_T_per_m"], "T/m",
            limit=b["mag_outer_radius_sensitivity_T_per_m"], comparison="info")
ok_trim = float(np.mean([-(b["lock_mechanical_trim_T"][1] + b["lock_coil_range_T"]) <= x["b0_T"] - main["b0_T"]["mean"] <= -b["lock_mechanical_trim_T"][0] + b["lock_coil_range_T"]
                         for x in raw[("A", "specified")]]))
rec.require("REQ-MAG-004", "builds whose centre field is inside the mechanical and coil trims about the mean (fraction)", ok_trim, "-", comparison="info")
bore_min = design_number("mag_clear_bore_min_m", "REQ-MAG-005", r"clear bore ([\d.]+) or more", scale=1e-3)
rec.require("REQ-MAG-005", "clear bore between bar corners", env["clear_bore_m"], "m", limit=bore_min, comparison=">=")
for key, name, half in (("outside_diameter_m", "outside diameter over bar corners", 0.05e-3), ("length_m", "length", 0.05e-3)):
    ref = b["mag_" + key]
    rec.require("REQ-MAG-005", name, env[key], "m", limit=(ref - half, ref + half), comparison="within")
rec.require("REQ-MAG-005", "mass of the 60 bars", env["mass_kg"], "kg", limit=(b["mag_mass_kg"] - 0.005, b["mag_mass_kg"] + 0.005), comparison="within")
rec.require("REQ-MAG-005", "outside diameter with the outer layer at the 10 degree set point and the radius re-cut (case B)", case_b["envelope"]["outside_diameter_m"], "m",
            comparison="info")
rec.require("REQ-MAG-007", "spread after a move of the registration by the stability limits after shimming, without a new shim, 90th percentile",
            main["after_registration_move_at_the_limits"]["p90"], "T", limit=lim_shim, comparison="<=",
            note="as-assembled registration errors at the limits of the requirement are part of every build and are removed by the tray")
for name in CHI:
    rec.require("REQ-MAG-009", f"spread of the perfect magnet with permeable bars over the 2 mm cube, {name}", nominal[name]["spread_cube_T"], "T",
                limit=b["mag_spread_nominal_permeable_T"], comparison="info")
    rec.require("REQ-MAG-009", f"the same over the mount-C diamond, {name}", nominal[name]["spread_slab_T"], "T", limit=b["mag_spread_nominal_permeable_T"],
                comparison="info", note=f"uncertainty of the cell grid {nominal[name]['spread_slab_uncertainty_T'] / uT:.2f} uT")
rec.require("REQ-MAG-009", "spread over the diamond after the re-tune of gap, outer radius and angle modulation (anisotropic model)", tune["check_spread_slab_T"], "T",
            comparison="info")
hcj_cube = design_number("shim_cube_coercivity_min_A_per_m", "REQ-SHM-001", r"HcJ ([\d,]+) kA/m", scale=1e3)
h_cube = (nominal[MC_CHI]["b0_T"] + CUBE_POL / 3) / xa.MU0
rec.require("REQ-SHM-001", "field against the magnetisation in a shim cube placed against B0 (B0 plus its own demagnetising field)", h_cube, "A/m",
            limit=hcj_cube, comparison="<=", note="at 20 degrees C; the coercivity of NdFeB falls with temperature")
rec.require("REQ-SHM-001", "spread after the tray alone (three passes, cube moments 10 %), median", main["after_tray"]["median"], "T", comparison="info")
rec.require("REQ-SHM-001", "cubes used, median", main["cubes"]["median"], "-", comparison="info", note=f"most in one build {main['cubes']['max']}; "
            f"{main['cubes']['builds_with_a_full_site'] * 100:.0f} % of the builds fill at least one site")
rec.require("REQ-SHM-002", "first-order authority of the weakest of the three gradient modes", float(np.sort(su_a.mode_gradient)[-3]), "T/m/A",
            limit=b["shim_first_order_authority_min_T_per_m_per_A"], comparison=">=", note="modes defined over the mount-C diamond")
rec.require("REQ-SHM-002", "coil power with all eight modes at the current limit, each mode one series winding", float(np.sum(su_a.i_max**2 * su_a.r_mode)), "W",
            limit=b["shim_coil_power_max_W"], comparison="<=", note=f"18 separately driven loops at the limit: {float(np.sum(su_a.i_max**2 * su_a.r_loop)):.2f} W")
rec.require("REQ-SHM-002", "coil power after commissioning, median", main["coil_power_W"]["median"], "W", comparison="info",
            note=f"90th percentile {main['coil_power_W']['p90']:.2f} W; {main['builds_with_a_coil_mode_at_its_limit'] * 100:.0f} % of the builds have a mode at its limit")
rec.require("REQ-SHM-003", "points of the map", su_a.n_map, "-", limit=b["shim_map_points_min_count"], comparison=">=")
rec.require("REQ-SHM-003", "spread after commissioning with the map at the limits of the requirement (noise, position), 90th percentile", main["after_coils"]["p90"], "T",
            limit=lim_shim, comparison="<=")
spectra_req = design_number("shim_spectra_per_cycle_count", "REQ-SHM-004", r"(\d+) spectra")
rec.require("REQ-SHM-004", "spectra per shim cycle", main["spectra_per_cycle"], "-", limit=spectra_req, comparison="<=")
# the width resolution that REQ-SHM-004 asks of a spectrum, and the variation of the Monte Carlo that reads the width just that well
width_req = design_number("shim_line_width_resolution_fraction", "REQ-SHM-004", r"(\d+) %", scale=0.01)
at_req = next((k for k, v in mc.VARIANTS.items() if v == dict(width_noise=width_req)), None)
at_req = main.get("what_breaks", {}).get(at_req)
if at_req:
    rec.require("REQ-SHM-004", f"spread after commissioning when a spectrum gives the width to {width_req * 100:g} % (1 sigma) instead of "
                f"{cm.DEFAULTS['width_noise'] * 100:g} %, 90th percentile", at_req["after_coils"]["p90"], "T", comparison="info")
rec.require("REQ-SHM-005", "spread over the mount-C diamond after tray and coils, 90th percentile", main["after_coils"]["p90"], "T", limit=lim_shim, comparison="<=",
            note=f"line width read to {cm.DEFAULTS['width_noise'] * 100:g} % per spectrum; median {main['after_coils']['median'] / uT:.2f} uT; "
                 f"{main['after_coils'][yield_key(lim_shim)] * 100:.1f} % of the builds are at or below {lim_shim / uT:g} uT; largest {main['after_coils']['max'] / uT:.2f} uT")
if at_req:
    rec.require("REQ-SHM-005", f"the same with the line width read only as well as REQ-SHM-004 asks ({width_req * 100:g} % per spectrum, 1 sigma), 90th percentile",
                at_req["after_coils"]["p90"], "T", limit=lim_shim, comparison="<=",
                note=f"{main['what_breaks']['builds']} builds; median {at_req['after_coils']['median'] / uT:.2f} uT; "
                     f"{at_req['after_coils'][yield_key(lim_shim)] * 100:.1f} % of them are at or below {lim_shim / uT:g} uT")
for name in off_out["offsets_m"]:
    if name != "none":
        rec.require("REQ-SHM-005", f"the same with the installed diamond {name} off the origin of the probe map, 90th percentile", off_out[name]["after_coils"]["p90"], "T",
                    limit=lim_shim, comparison="info",
                    note=f"{off_out['builds']} paired builds (baseline of the same builds: median {off_out['none']['after_coils']['median'] / uT:.2f}, 90th percentile "
                         f"{off_out['none']['after_coils']['p90'] / uT:.2f} uT); median {off_out[name]['after_coils']['median'] / uT:.2f} uT; "
                         f"{off_out[name]['after_coils'][yield_key(lim_shim)] * 100:.0f} % at or below {lim_shim / uT:g} uT; with ideal coil currents the median is "
                         f"{off_out[name]['after_ideal_coils']['median'] / uT:.2f} uT; the basis sets no tolerance for this placement")
rec.require("REQ-GMD-003", "spread over the diamond after commissioning, largest of all builds", main["after_coils"]["max"], "T",
            limit=b["maser_field_spread_rms_max_T"], comparison="<=",
            note=f"{main['after_coils'][yield_key(b['maser_field_spread_rms_goal_T'])] * 100:.1f} % reach the goal of {b['maser_field_spread_rms_goal_T'] / uT:g} uT")
rec.require("REQ-GMD-003", "share of the magnet and shim allocation used, 90th percentile over allocation", main["after_coils"]["p90"] / b["maser_field_spread_magnet_allocation_T"], "-",
            comparison="info")
tp = trim["permeable"]
rec.require("REQ-LCK-002", "upward trim from the 10 degree set point", tp["up_from_set_point_T"], "T", limit=b["lock_mechanical_trim_T"][1], comparison=">=")
rec.require("REQ-LCK-002", "downward trim from the 10 degree set point to full rotation", tp["down_from_set_point_T"], "T", limit=-b["lock_mechanical_trim_T"][0], comparison=">=",
            note="from the listed state (0 degree) the range is +0 / -" + f"{tp['drop_at_full_rotation_T'] * 1e3:.2f} mT; set points that give both limits: "
                 + (f"{math.degrees(tp['set_point_window_rad'][0]):.2f} to {math.degrees(tp['set_point_window_rad'][1]):.2f} degree" if tp["set_point_window_rad"] else "none"))
rec.require("REQ-LCK-002", "spread over the diamond of the perfect magnet at the 10 degree set point (case B)", case_b["spread_slab_T"], "T", comparison="info")
if "mag_outer_radius_at_trim_set_point_m" in b:
    rec.require("REQ-MAG-001", "outer-layer radius that gives the operating field with the trim at its set point, nominal remanence, permeable bars (anisotropic)",
                recut[f"{MC_CHI}; B, set point 10 degree; Br {J_REM:.3f} T"]["outer_radius_m"], "m", limit=b["mag_outer_radius_at_trim_set_point_m"], comparison="info",
                note=f"isotropic bars: {recut[f'isotropic; B, set point 10 degree; Br {J_REM:.3f} T']['outer_radius_m'] * 1e3:.3f} mm; the value of the basis is that of rigid bars "
                     "with the permeability factor; the radius is re-cut for the delivered lot in any case (REQ-MAG-004)")
if "REQ-TWN-006" in b["requirements"]:
    rec.require("REQ-TWN-006", "centre field of XA from the block list, rigid bars of the design polarisation times the permeability factor", b_centre, "T",
                limit=(v0 - vt, v0 + vt), comparison="within",
                note="the other statements of this requirement are met by this study as a study (full-rebuild Monte Carlo, bounded least squares with a power "
                     "term, permeable-bar nominal spread reported); bringing the model into the twin code is the work of another package")

# ------------------------------------------------------------------ 7 outputs, maps for S16, figures
rec.output("rigid_bar_model", rigid_stats)
rec.output("nominal_with_permeable_bars", nominal)
rec.output("field_inside_the_bars", dict(permeable=h_work, rigid_fine_grid=dict(min_A_per_m=float(h_rigid.min()), at_bar_centres_A_per_m=float(
    np.einsum("ni,ni->n", (rigid.field(rigid.cen) - rigid.j_lab()) / xa.MU0, rigid.rot[:, :, 0]).min()))))
rec.output("envelope_as_listed", env)
rec.output("walls_between_pockets_as_listed_m", web0)
rec.output("walls_after_the_largest_cut_m", web_cut)
rec.output("outer_radius_recut", recut)
rec.output("retune", tune)
rec.output("retune_for_isotropic_bars", tune_iso)
rec.output("rotation_trim", dict(rigid=scan_rigid, permeable=scan_perm, summary=trim))
rec.output("case_b_set_point", case_b)
rec.output("forces", dict(half_stack_repulsion_N=float(f_half[2]), lateral_N=[float(f_half[0]), float(f_half[1])],
                          bar_force_max_N=float(np.linalg.norm(bar_f, axis=1).max()), bar_torque_about_its_axis_max_Nm=float(np.abs(bar_t[:, 2]).max()),
                          bar_axial_force_N=dict(inner=[float(bar_f[rigid.layer[distinct] == 0, 2].min()), float(bar_f[rigid.layer[distinct] == 0, 2].max())],
                                                 outer=[float(bar_f[rigid.layer[distinct] == 1, 2].min()), float(bar_f[rigid.layer[distinct] == 1, 2].max())])))
rec.output("coil_modes", dict(rms_over_the_diamond_T_per_A=su_a.sk, gradient_T_per_m_per_A=su_a.mode_gradient, resistance_ohm=su_a.r_mode, loop_resistance_ohm=su_a.r_loop,
                              turns_per_loop_position_all_modes=(np.abs(su_a.weights).sum(axis=1) * su_a.coil["turns"])))
rec.output("one_cube", dict(rms_over_the_diamond_T=[float(np.std(su_a.tray_model[:, 1], axis=1).min()), float(np.std(su_a.tray_model[:, 1], axis=1).max())]))
rec.output("monte_carlo_model_check", check)
rec.output("monte_carlo", mc_out)
rec.output("monte_carlo_machine_time_s", mc_seconds)
rec.output("monte_carlo_machines", sorted(mc_machines))
rec.output("builds_total", int(sum(v["builds"] for v in mc_out.values())))
rec.output("diamond_off_the_map_frame", off_out)
np.savez_compressed(WRITE / "maps_nominal.npz", points=su_a.slab, plate=su_a.plate, e_b0=su_a.e_b0, rigid=rigid_f[i_slab], permeable_isotropic=best["isotropic"][i_slab],
                    permeable_anisotropic=best["anisotropic"][i_slab], retuned=f_t[1:], coil_modes=su_a.mode_resp)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for name in CHI:
    tab = nominal[name]["first_order"]
    n = [t["grid"][0] for t in tab]
    axs[0].plot(n, [t["spread_slab_T"] / uT for t in tab], "o-", label=f"{name}, first order")
    axs[0].axhline(nominal[name]["first_order_extrapolated_spread_slab_T"] / uT, ls=":", color="0.5")
    axs[1].plot(n, [t["spread_cube_T"] / uT for t in tab], "o-", label=f"{name}, first order")
axs[0].set_title("Perfect magnet, permeable bars: mount-C diamond", fontsize=9)
axs[1].set_title("The same over the 2 mm cube", fontsize=9)
for a in axs:
    a.set_xlabel("cells across a bar")
    a.set_ylabel("rms spread of |B| (uT)")
    a.legend(fontsize=7)
fig.tight_layout()
fig.savefig(WRITE / "fig_convergence.png", dpi=110)
rec.figure("fig_convergence.png")
plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
for a, (label, f) in zip(axs, (("rigid bars", rigid_f[i_slab]), (f"permeable bars ({MC_CHI})", best[MC_CHI][i_slab]), ("after the re-tune", f_t[1:]))):
    m = np.linalg.norm(f, axis=1)
    sc = a.scatter(su_a.slab[:, 0] * 1e3, su_a.slab[:, 2] * 1e3, c=(m - m.mean()) / uT, s=10, cmap="coolwarm")
    a.set_title(f"{label}: {m.std() / uT:.2f} uT rms", fontsize=9)
    a.set_xlabel("x along B0 (mm)")
    a.set_ylabel("z along the bore (mm)")
    a.set_aspect("equal")
    fig.colorbar(sc, ax=a, label="|B| - mean (uT)")
fig.tight_layout()
fig.savefig(WRITE / "fig_nominal_map.png", dpi=110)
rec.figure("fig_nominal_map.png")
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
bins = np.geomspace(0.3, 400, 70)
bb = [x["base"] for x in raw[("A", "specified")]]
for key, lab, c in (("as_built", "as built", "0.5"), ("after_tray", "after the tray", "C0"), ("final", "after tray and coils", "C3")):
    axs[0].hist(np.array([x[key] for x in bb]) / uT, bins=bins, histtype="step", color=c, label=lab)
for lim, ls in ((3, "--"), (4.3, ":"), (10, "-")):
    axs[0].axvline(lim, color="k", ls=ls, lw=0.8)
axs[0].set_xscale("log")
axs[0].set_xlabel("rms spread of |B| over the diamond (uT)")
axs[0].set_ylabel("builds")
axs[0].set_title(f"Tier specified, {len(bb)} full rebuilds", fontsize=9)
axs[0].legend(fontsize=7)
for (tag, tier), builds in raw.items():
    v = np.sort([x["base"]["final"] for x in builds]) / uT
    axs[1].plot(v, (np.arange(len(v)) + 1) / len(v), label=f"{'listed geometry' if tag == 'A' else '10 degree set point'}, {tier} ({len(v)})")
axs[1].axvline(3, color="k", ls="--", lw=0.8)
axs[1].set_xlabel("spread after tray and coils (uT)")
axs[1].set_ylabel("fraction of builds")
axs[1].set_xlim(0.5, 6)
axs[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(WRITE / "fig_commissioning.png", dpi=110)
rec.figure("fig_commissioning.png")
plt.close(fig)

if "what_breaks" in main:
    wb = main["what_breaks"]
    names = ["baseline_same_builds"] + [k for k in wb if k not in ("builds", "baseline_same_builds", "coils_only")]
    fig, a = plt.subplots(figsize=(10, 4.2))
    med = [wb[k]["after_coils"]["median"] / uT for k in names]
    p90 = [wb[k]["after_coils"]["p90"] / uT for k in names]
    a.bar(range(len(names)), p90, color="0.8", label="90th percentile")
    a.bar(range(len(names)), med, color="C0", width=0.5, label="median")
    a.axhline(3, color="k", ls="--", lw=0.8)
    a.set_xticks(range(len(names)))
    a.set_xticklabels([k.replace("_same_builds", "") for k in names], rotation=60, ha="right", fontsize=7)
    a.set_ylabel("spread after tray and coils (uT)")
    a.set_title(f"What breaks the procedure: one change at a time, {wb['builds']} builds", fontsize=9)
    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(WRITE / "fig_what_breaks.png", dpi=110)
    rec.figure("fig_what_breaks.png")
    plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for label, scan in (("rigid bars", scan_rigid), ("permeable bars", scan_perm)):
    deg = np.degrees([s["rotation_rad"] for s in scan])
    axs[0].plot(deg, [(s["b0_T"] - scan[0]["b0_T"]) * 1e3 for s in scan], "o-", label=label)
    axs[1].plot(deg, [s["spread_T"] / uT for s in scan], "o-", label=label + (" (coarse cells)" if "perm" in label else ""))
axs[0].set_ylabel("change of the centre field (mT)")
axs[1].set_ylabel("rms spread over the diamond (uT)")
for a in axs:
    a.set_xlabel("rotation of the outer layer (degree)")
    a.legend(fontsize=7)
fig.tight_layout()
fig.savefig(WRITE / "fig_trim.png", dpi=110)
rec.figure("fig_trim.png")
plt.close(fig)

rec.note("Every number is from a model. Nothing has been built or measured.")
rec.note("The Monte Carlo ran in chunks (mc/*.json); their machine time is in outputs.monte_carlo_machine_time_s, the run time below is that of the last pass over them.")
rec.write(RECORD)
