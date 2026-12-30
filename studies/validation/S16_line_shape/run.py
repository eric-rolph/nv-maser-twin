"""S16: the spin line of the diamond on the real field of magnet XA.

    python studies/validation/S16_line_shape/run.py            full study (a few seconds; it reads the field maps of S15)
    python studies/validation/S16_line_shape/run.py --quick    six builds and forty alignment draws

For every voxel of the mount-C diamond the line frequency follows from the field vector by exact
diagonalisation of the spin-1 Hamiltonian (magnitude and tilt).  The voxel frequencies, each broadened by the
intrinsic Lorentzian and split by the 14N hyperfine interaction, give the line: its width, the figure of merit
[NV-] x T2*_eff and the cooperativity that follows.  The alignment procedure (cradle and insert tilt, minimise
the line frequency) is simulated on the shimmed maps, for one diamond axis and for two plates whose axes differ.
Field maps: studies/validation/S15_magnet_xa/maps_nominal.npz and mc/A_specified_000.npz.
Nothing here has been built or measured.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S15 = HERE.parent / "S15_magnet_xa"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(S15))
import commission as cm  # noqa: E402
import xalib as xa  # noqa: E402
from vp import Record, basis  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
T0 = time.time()
SEED = 16
b = basis()
rec = Record("S16", "Spin line on the real field of magnet XA", __file__, quick=args.quick, seed=SEED)
GAMMA, D = b["const_nv_gamma_Hz_per_T"], b["const_nv_zero_field_splitting_Hz"]
FW_L = 1.0 / (math.pi * b["diamond_t2star_s"])
A_HF = cm.A14_HZ
NV = b["diamond_nv_minus_fraction"]
uT, MHz, deg = 1e-6, 1e6, math.pi / 180

# Two numbers that the re-issued basis holds (REQ-GMD-012) and the first issue did not; there they are those of
# the second verification of the basis (C1): miscut of a catalogue plate, largest mutual angle of paired plates.
PAIRING_IN_BASIS = "REQ-GMD-012" in b["requirements"]
MISCUT_MAX = b.get("diamond_plate_miscut_max_rad", 3.0 * deg)
PAIRED_MAX = b.get("diamond_plate_mutual_angle_max_rad", 1.0 * deg)
# inputs the basis does not hold
MOUNT_SIGMA = 0.3 * deg           # error of the wedge mount, per axis
CENTRE_NOISE = 5e3                # Hz, standard deviation of a measured line centre (about 1 % of the width)
TRIM_TURN = 3.48 * deg            # direction of B0 at the 10 degree set point of the rotation trim (second verification, C5 and C20)
if (S15 / "results.json").exists():
    TRIM_TURN = abs(json.loads((S15 / "results.json").read_text(encoding="utf-8"))["outputs"]["case_b_set_point"]["field_angle_rad"])
N_ALIGN = 40 if args.quick else 400
rec.input("14N hyperfine splitting (Hz)", A_HF, "Felton 2009 as used by the gain-medium memo (L via the memo)")
rec.input("miscut of a catalogue plate, largest (rad)", MISCUT_MAX, "diamond_plate_miscut_max_rad where the basis holds it, otherwise the Element Six product page as read by "
          "_verify_basis_maser.md (L via the report); drawn with 1 sigma of half this per axis")
rec.input("mutual angle of paired plates, largest (rad)", PAIRED_MAX, "diamond_plate_mutual_angle_max_rad where the basis holds it, otherwise _verify_basis_maser.md C1")
rec.input("error of the wedge mount, 1 sigma per axis (rad)", MOUNT_SIGMA, "engineering estimate")
rec.input("standard deviation of a measured line centre (Hz)", CENTRE_NOISE, "engineering estimate: 1 % of the line width")
rec.input("turn of the field direction at the 10 degree set point of the rotation trim (rad)", TRIM_TURN,
          "outputs.case_b_set_point of S15 when its results.json exists, otherwise 3.48 degree from _verify_basis_maser.md C5 and C20")


def log(*a):
    print(f"[{time.time() - T0:6.1f} s]", *a, flush=True)


# ------------------------------------------------------------------ line model
def line(freqs):
    """(FWHM of the central line, T2*_eff = half the peak of the normalised line, rms of the voxel frequencies)."""
    w, _, peak = cm.line_width(np.ascontiguousarray(freqs, dtype=float), FW_L, A_HF)
    return float(w), 0.5 * float(peak), float(np.std(freqs))


def gauss_freqs(sigma_t, n=4000):
    from scipy.special import erfinv

    return GAMMA * sigma_t * math.sqrt(2.0) * erfinv(2.0 * (np.arange(n) + 0.5) / n - 1.0)


def voxel_freqs(field, axis=None, plate=None, axes=None):
    """Line frequency of every voxel.  axis: one NV axis for all voxels (default: the mean field direction);
    axes with plate: one axis per plate."""
    if axes is not None:
        out = np.empty(len(field))
        for p, ax in enumerate(axes):
            out[plate == p] = xa.nv_line_hz(field[plate == p], ax, D, GAMMA)
        return out
    if axis is None:
        axis = field.mean(axis=0)
    return xa.nv_line_hz(field, axis, D, GAMMA)


T2_REF = line(gauss_freqs(b["maser_field_spread_rms_max_T"]))[1]      # the spread at which the design value of C0 is stated
T2_ZERO = line(np.zeros(8))[1]


def c0_of(t2eff):
    return b["perf_maser_c0_design"] * t2eff / T2_REF


# ------------------------------------------------------------------ solver checks
bt = np.array([[0.2, 0, 0], [b["maser_b0_T"], 0, 0], [0.6, 0, 0]])
rec.validate("line of an aligned spin against gamma B - D (Hz), largest difference at 0.2, 0.452 and 0.6 T",
             float(np.abs(xa.nv_line_hz(bt, (1, 0, 0), D, GAMMA) - (GAMMA * bt[:, 0] - D)).max()), 0.0, 1.0, "closed form above the level crossing", relative=False)
th = 0.1 * deg
tilted = xa.nv_line_hz(np.array([[b["maser_b0_T"] * math.cos(th), b["maser_b0_T"] * math.sin(th), 0.0]]), (1, 0, 0), D, GAMMA)[0]
rec.validate("tilt coefficient of the line at 0.1 degree against the basis (Hz/rad2)", float((tilted - (GAMMA * b["maser_b0_T"] - D)) / th**2),
             b["maser_tilt_coefficient_Hz_per_rad2"], 1e-3, "maser_tilt_coefficient_Hz_per_rad2 (+1.487 MHz/deg2)")
# the design value of the figure of merit: its own key in the re-issued basis; in the first issue the key of the minimum held it
FOM_KEY = "diamond_figure_of_merit_design_s" if "diamond_figure_of_merit_design_s" in b else "diamond_figure_of_merit_min_s"
rec.validate("figure of merit [NV-] x T2*_eff of the nominal diamond without field spread against the basis (s)", NV * T2_ZERO,
             b[FOM_KEY], 2e-3, FOM_KEY + " (0.40 ppm us; _verify_basis_maser.md: 0.39993)")
rec.validate("cooperativity at 2 uT rms from the line model, scaled from the design value at 10 uT, against the basis", c0_of(line(gauss_freqs(2e-6))[1]),
             b["perf_maser_c0_at_shimmed_field"], 0.02, "perf_maser_c0_at_shimmed_field (7.0)")
wg = 2.0 * math.sqrt(2.0 * math.log(2.0)) * 10e-6 * GAMMA
rec.validate("width of one line with a Gaussian spread of 10 uT against the Voigt width formula (Hz)", float(cm.line_width(gauss_freqs(10e-6), FW_L, 1e12)[0]),
             0.5346 * FW_L + math.sqrt(0.2166 * FW_L**2 + wg**2), 1e-3, "w = 0.5346 wL + sqrt(0.2166 wL^2 + wG^2)")

# ------------------------------------------------------------------ field maps of S15
nom = np.load(S15 / "maps_nominal.npz")
chunk = S15 / "mc" / "A_specified_000.npz"
if not chunk.exists() and args.quick:
    chunk = S15 / "out" / "mc_quick" / "A_specified_000.npz"
if not chunk.exists():
    raise SystemExit("the field maps of S15 are missing: run studies/validation/S15_magnet_xa/run.py first")
mcz = np.load(chunk)
for maps in (S15 / "maps_nominal.npz", chunk):
    rec.input_file(maps)                                                       # new maps make this record stale
plate = nom["plate"]
fields = mcz["mean"][:, None, None, :] + mcz["deviation"].astype(float)          # (builds, stages, voxels, 3)
stages = [str(s) for s in mcz["stages"]]
if args.quick:
    fields = fields[:6]
n_build = len(fields)
rec.input("field maps", dict(nominal="studies/validation/S15_magnet_xa/maps_nominal.npz", builds=chunk.relative_to(HERE.parent).as_posix(), builds_used=n_build),
          "S15: the first builds of the Monte Carlo of tier specified, as built, after the tray, after tray and coils")
s15 = None
if (S15 / "results.json").exists():
    s15 = json.loads((S15 / "results.json").read_text(encoding="utf-8"))
    rec.input_file(S15 / "results.json")
    if s15["quick"] and not args.quick:
        raise SystemExit("the record of S15 is that of a quick run, so its maps are coarse: run studies/validation/S15_magnet_xa/run.py in full first")
    rec.input("results of S15", dict(quick=s15["quick"], basis_sha256=s15["basis_sha256"]), "studies/validation/S15_magnet_xa/results.json")
else:
    rec.input("results of S15", None, "not present: the limits of the design basis are used alone")


def describe(field):
    f = voxel_freqs(field)
    w, t2, s = line(f)
    return dict(spread_T=float(np.linalg.norm(field, axis=1).std()), line_rms_Hz=s, line_rms_over_gamma_spread=s / (GAMMA * float(np.linalg.norm(field, axis=1).std())),
                width_Hz=w, t2star_eff_s=t2, figure_of_merit_s=NV * t2, c0=c0_of(t2), c0_over_c0_without_spread=t2 / T2_ZERO)


nominal = {k: describe(nom[k]) for k in ("rigid", "permeable_isotropic", "permeable_anisotropic", "retuned")}
per_stage = {s: [describe(fields[i, j]) for i in range(n_build)] for j, s in enumerate(stages)}


def summary(rows, key):
    v = np.array([r[key] for r in rows])
    return dict(median=float(np.median(v)), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)), min=float(v.min()), max=float(v.max()))


stage_stats = {s: {k: summary(rows, k) for k in ("spread_T", "line_rms_Hz", "width_Hz", "t2star_eff_s", "figure_of_merit_s", "c0", "c0_over_c0_without_spread",
                                                  "line_rms_over_gamma_spread")} for s, rows in per_stage.items()}
log("after tray and coils: width", round(stage_stats["final"]["width_Hz"]["median"] / MHz, 3), "MHz, C0", round(stage_stats["final"]["c0"]["median"], 2))

# the line with the axis held 0.5 degree off the mean field: the spread of direction over the diamond adds to the line
ratio_tilt = []
for i in range(n_build):
    fld = fields[i, stages.index("final")]
    m = fld.mean(axis=0) / np.linalg.norm(fld.mean(axis=0))
    worst = 0.0
    for perp in ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        ax = m + math.tan(b["maser_tilt_max_rad"]) * np.array(perp)
        worst = max(worst, float(np.std(voxel_freqs(fld, axis=ax))))
    ratio_tilt.append(worst / (GAMMA * float(np.linalg.norm(fld, axis=1).std())))

# width against spread: what the observable has to resolve
sig = np.linspace(0.0, 12e-6, 49)
w_single = np.array([cm.line_width(gauss_freqs(s) if s else np.zeros(8), FW_L, 1e12)[0] for s in sig])
w_triplet = np.array([line(gauss_freqs(s) if s else np.zeros(8))[0] for s in sig])
resolve = dict(width_without_spread_Hz=float(w_triplet[0]), width_single_line_without_spread_Hz=float(w_single[0]),
               width_increase_at_2uT=float(np.interp(2e-6, sig, w_triplet) / w_triplet[0] - 1),
               width_increase_at_the_shim_limit=float(np.interp(b["shim_spread_after_shimming_max_T"], sig, w_triplet) / w_triplet[0] - 1),
               width_increase_at_the_goal=float(np.interp(b["maser_field_spread_rms_goal_T"], sig, w_triplet) / w_triplet[0] - 1),
               spread_for_a_5_per_cent_wider_line_T=float(np.interp(1.05 * w_triplet[0], w_triplet, sig)),
               width_change_between_2_and_3_uT=float((np.interp(3e-6, sig, w_triplet) - np.interp(2e-6, sig, w_triplet)) / w_triplet[0]))

# ------------------------------------------------------------------ alignment procedure (REQ-SHM-006)
rng = np.random.default_rng(SEED)
RANGE = b["shim_alignment_range_rad"]                  # cradle about the bore axis, insert tilt about the transverse axis
if "shim_alignment_resolution_rad" in b:
    STEP = b["shim_alignment_resolution_rad"]
else:                                              # the first issue had the number in the text of the requirement only
    _m = re.search(r"([\d.]+) degree resolution", str(b["requirements"]["REQ-SHM-006"]["value"]))
    if not _m:
        raise SystemExit("design basis: neither the key shim_alignment_resolution_rad nor the resolution in the text of REQ-SHM-006 was found")
    STEP = float(_m.group(1)) * deg


def rot_field(field, alpha, beta):
    """The field seen by the diamond when the cradle turns the magnet by alpha about z and the insert is
    tilted by beta about y."""
    return field @ (xa.rot_axis((0, 1, 0), -beta) @ xa.rot_z(alpha)).T


def draw_axis(max_angle):
    while True:
        e = rng.normal(0.0, max_angle / 2, 2)
        if np.hypot(*e) <= max_angle:
            return e


def axis_of(e):
    v = np.array([1.0, e[0], e[1]])
    return v / np.linalg.norm(v)


def align(field, axes, offset):
    """Two rounds of a scan of each adjuster with a parabola through the measured line centres.
    offset: the known turn of the field that the cradle has to take out first (rad).  The search runs on
    adjusters of twice the specified range, so that the result is the setting that is needed; the setting
    that the real adjusters reach is this one limited to their range."""
    wide = 2.0 * np.array(RANGE)
    setting = np.array([-offset, 0.0])
    for half in (None, 1.0 * deg):
        for k in (0, 1):
            lo = -wide[k] if half is None else max(-wide[k], setting[k] - half)
            hi = wide[k] if half is None else min(wide[k], setting[k] + half)
            xs = np.linspace(lo, hi, 9)
            ys = []
            for x in xs:
                s = setting.copy()
                s[k] = x
                ys.append(float(np.mean(voxel_freqs(rot_field(field, s[0], s[1]), plate=plate, axes=axes))) + rng.normal(0.0, CENTRE_NOISE))
            c2, c1, _ = np.polyfit(xs, ys, 2)
            best = -c1 / (2 * c2) if c2 > 0 else xs[int(np.argmin(ys))]
            setting[k] = round(float(np.clip(best, -wide[k], wide[k])) / STEP) * STEP
    return setting, np.clip(setting, -np.array(RANGE), np.array(RANGE))


CASES = {"one axis (plates aligned to each other)": "same", "two plates paired within 1.0 degree": "paired", "two catalogue plates, not paired": "free"}
align_out, align_rows = {}, {}
for label, offset in (("as listed (no rotation of the outer layer)", 0.0), ("10 degree set point of the rotation trim", TRIM_TURN)):
    for case, mode in CASES.items():
        rows = []
        for _ in range(N_ALIGN):
            fld = fields[rng.integers(n_build), stages.index("final")]
            fld = fld @ xa.rot_z(offset).T                                   # the trim turns the field; the cradle takes it out again
            mount = rng.normal(0.0, MOUNT_SIGMA, 2)
            e1 = draw_axis(MISCUT_MAX)
            if mode == "same":
                e2 = e1.copy()
            elif mode == "paired":
                ang, mag = rng.uniform(0, 2 * math.pi), rng.uniform(0, PAIRED_MAX)
                e2 = e1 + mag * np.array([math.cos(ang), math.sin(ang)])
            else:
                e2 = draw_axis(MISCUT_MAX)
            axes = [axis_of(e1 + mount), axis_of(e2 + mount)]
            needed, setting = align(fld, axes, offset)
            clipped = bool(np.any(np.abs(needed) > np.array(RANGE) + 1e-12))
            seen = rot_field(fld, setting[0], setting[1])
            m = seen.mean(axis=0) / np.linalg.norm(seen.mean(axis=0))
            tilts = [math.acos(min(1.0, abs(float(m @ ax)))) for ax in axes]
            f_al = voxel_freqs(seen, plate=plate, axes=axes)
            w, t2, s = line(f_al)
            t2_ideal = line(voxel_freqs(fld))[1]
            cen = [float(np.mean(f_al[plate == p])) for p in (0, 1)]
            rows.append(dict(tilt_worse_plate=max(tilts), mutual=math.acos(min(1.0, float(axes[0] @ axes[1]))), cradle=needed[0], insert=needed[1], clipped=clipped,
                             split_Hz=abs(cen[0] - cen[1]), c0_factor=t2 / t2_ideal, line_shift_Hz=float(np.mean(f_al) - np.mean(voxel_freqs(fld)))))
        align_rows[f"{label}; {case}"] = rows
        col = lambda k: np.array([r[k] for r in rows])  # noqa: E731
        align_out[f"{label}; {case}"] = dict(
            draws=len(rows), tilt_of_the_worse_plate_rad=dict(median=float(np.median(col("tilt_worse_plate"))), p95=float(np.percentile(col("tilt_worse_plate"), 95)),
                                                                max=float(col("tilt_worse_plate").max())),
            within_the_tilt_limit=float(np.mean(col("tilt_worse_plate") <= b["maser_tilt_max_rad"])),
            mutual_angle_rad=dict(median=float(np.median(col("mutual"))), p95=float(np.percentile(col("mutual"), 95))),
            cradle_needed_rad=dict(p99_abs=float(np.percentile(np.abs(col("cradle")), 99)), max_abs=float(np.abs(col("cradle")).max())),
            insert_tilt_needed_rad=dict(p99_abs=float(np.percentile(np.abs(col("insert")), 99)), max_abs=float(np.abs(col("insert")).max())),
            adjuster_range_too_small=float(np.mean(col("clipped"))),
            line_split_between_the_plates_Hz=dict(median=float(np.median(col("split_Hz"))), p95=float(np.percentile(col("split_Hz"), 95))),
            c0_factor=dict(median=float(np.median(col("c0_factor"))), p10=float(np.percentile(col("c0_factor"), 10)), min=float(col("c0_factor").min())),
            line_shift_Hz=dict(median=float(np.median(col("line_shift_Hz"))), p95=float(np.percentile(col("line_shift_Hz"), 95))))
        log(label, "|", case, "| tilt p95", round(align_out[f"{label}; {case}"]["tilt_of_the_worse_plate_rad"]["p95"] / deg, 3), "deg; C0 factor median",
            round(align_out[f"{label}; {case}"]["c0_factor"]["median"], 3), "; range too small in", align_out[f"{label}; {case}"]["adjuster_range_too_small"])

# ------------------------------------------------------------------ checks of the alignment statistics
# (after the draws above, so that these use the random stream behind them)
r_drawn = np.array([np.hypot(*draw_axis(MISCUT_MAX)) for _ in range(4000)])
x2 = 2.0                                           # (largest angle)^2 / (2 sigma^2) with sigma = half the largest angle
rec.validate("drawn miscut of a plate: rms angle against the closed form for a two-axis normal distribution cut off at the largest angle (rad)",
             float(np.sqrt(np.mean(r_drawn**2))), MISCUT_MAX / 2 * math.sqrt(2.0 * (1.0 - (1.0 + x2) * math.exp(-x2)) / (1.0 - math.exp(-x2))), 0.05,
             "truncated Rayleigh distribution, 4,000 draws")
free = align_rows["as listed (no rotation of the outer layer); two catalogue plates, not paired"]
ratio = [r["tilt_worse_plate"] / (0.5 * r["mutual"]) for r in free if r["mutual"] > 1.0 * deg]
rec.validate("two plates that are not parallel: tilt left on the worse plate over half their mutual angle, median of the draws with more than 1 degree between the plates",
             float(np.median(ratio)), 1.0, 0.10, "closed form: the mean line frequency grows with tilt1^2 + tilt2^2, which is smallest on the bisector")

# ------------------------------------------------------------------ requirements
fin = stage_stats["final"]
a_same = align_out["as listed (no rotation of the outer layer); one axis (plates aligned to each other)"]
a_pair = align_out["as listed (no rotation of the outer layer); two plates paired within 1.0 degree"]
a_free = align_out["as listed (no rotation of the outer layer); two catalogue plates, not paired"]
b_same = align_out["10 degree set point of the rotation trim; one axis (plates aligned to each other)"]
rec.require("REQ-GMD-003", "rms spread of the line over the diamond after tray and coils, as a field, largest of the builds", fin["line_rms_Hz"]["max"] / GAMMA, "T",
            limit=b["maser_field_spread_rms_max_T"], comparison="<=", note=f"median {fin['line_rms_Hz']['median'] / GAMMA / uT:.2f} uT; "
            f"cooperativity over its value without spread: median {fin['c0_over_c0_without_spread']['median']:.3f}, lowest {fin['c0_over_c0_without_spread']['min']:.3f}")
rec.require("REQ-GMD-003", "the same held 0.5 degree off the axis, over gamma times the spread of |B| (largest of the builds)", float(np.max(ratio_tilt)), "-", comparison="info",
            note="the spread of the field direction over the diamond adds this much to the line")
rec.require("REQ-GMD-004", "tilt of B0 from <111> after the alignment procedure, 95th percentile, plates aligned to each other", a_same["tilt_of_the_worse_plate_rad"]["p95"], "rad",
            limit=b["maser_tilt_max_rad"], comparison="<=")
rec.require("REQ-GMD-004", "the same for the worse of two plates paired within 1.0 degree", a_pair["tilt_of_the_worse_plate_rad"]["p95"], "rad",
            limit=b["maser_tilt_max_rad"], comparison="<=")
# plates that are not paired: judged where the basis allows them (first issue), shown for information where it asks for pairing (REQ-GMD-012)
rec.require("REQ-GMD-004", "the same for the worse of two catalogue plates that are not paired", a_free["tilt_of_the_worse_plate_rad"]["p95"], "rad",
            limit=b["maser_tilt_max_rad"], comparison="info" if PAIRING_IN_BASIS else "<=", note=f"the procedure finds the bisector; each plate keeps half the mutual angle; "
            f"cooperativity factor median {a_free['c0_factor']['median']:.2f}, lowest tenth {a_free['c0_factor']['p10']:.2f}"
            + ("; not judged, because REQ-GMD-012 asks for paired plates" if PAIRING_IN_BASIS else ""))
if PAIRING_IN_BASIS:
    rec.require("REQ-GMD-012", "tilt left on the worse plate when the plates are paired within the limit of this requirement (mutual angle uniform up to it), 95th percentile",
                a_pair["tilt_of_the_worse_plate_rad"]["p95"], "rad", limit=b["maser_tilt_max_rad"], comparison="<=",
                note=f"{a_pair['within_the_tilt_limit'] * 100:.0f} % of the draws are within the tilt limit; a pair at the limit keeps half of it, "
                     f"{PAIRED_MAX / 2 / deg:.2f} degree, before any alignment error, so the pairing limit leaves no margin; without pairing: "
                     f"{a_free['tilt_of_the_worse_plate_rad']['p95'] / deg:.2f} degree and {a_free['within_the_tilt_limit'] * 100:.0f} % within the limit")
rec.require("REQ-SHM-004", "increase of the line width from no spread to 2 uT rms", resolve["width_increase_at_2uT"], "-", comparison="info",
            note=f"a 5 % wider line is {resolve['spread_for_a_5_per_cent_wider_line_T'] / uT:.2f} uT rms; between 2 and 3 uT the width changes by "
                 f"{resolve['width_change_between_2_and_3_uT'] * 100:.1f} %")
if s15 and "what_breaks" in s15["outputs"]["monte_carlo"].get("A_specified", {}):
    wb = s15["outputs"]["monte_carlo"]["A_specified"]["what_breaks"]
    for key, text in (("width_noise_5pct", "5 %"), ("width_noise_10pct", "10 %")):
        if key in wb:
            rec.require("REQ-SHM-004", f"spread after commissioning when one spectrum gives the width to {text} (1 sigma), 90th percentile (S15)", wb[key]["after_coils"]["p90"], "T",
                        limit=b["shim_spread_after_shimming_max_T"], comparison="<=" if key == "width_noise_5pct" else "info")
rec.require("REQ-SHM-005", "rms spread of the line over the diamond after tray and coils, as a field, 90th percentile of the builds", fin["line_rms_Hz"]["p90"] / GAMMA, "T",
            limit=b["shim_spread_after_shimming_max_T"], comparison="<=", note=f"{n_build} builds; width of the central line median {fin['width_Hz']['median'] / MHz:.3f} MHz, "
            f"90th percentile {fin['width_Hz']['p90'] / MHz:.3f} MHz")
rec.require("REQ-SHM-006", "cradle angle needed, 99th percentile (magnet as listed)", a_same["cradle_needed_rad"]["p99_abs"], "rad", limit=RANGE[0], comparison="<=")
rec.require("REQ-SHM-006", "insert tilt needed, 99th percentile", a_same["insert_tilt_needed_rad"]["p99_abs"], "rad", limit=RANGE[1], comparison="<=")
rec.require("REQ-SHM-006", "cradle angle needed, 99th percentile, magnet at the 10 degree set point of the rotation trim", b_same["cradle_needed_rad"]["p99_abs"], "rad",
            limit=RANGE[0], comparison="<=", note=f"the trim turns the field by {TRIM_TURN / deg:.2f} degree, which the cradle has to take out before the miscut; the range is too small in "
            f"{b_same['adjuster_range_too_small'] * 100:.0f} % of the draws")
rec.require("REQ-SHM-006", "tilt left by the procedure with 0.1 degree steps, 95th percentile (one axis)", a_same["tilt_of_the_worse_plate_rad"]["p95"], "rad", comparison="info",
            note=f"line shift left by it: median {a_same['line_shift_Hz']['median'] / 1e3:.1f} kHz")
rec.require("REQ-MSR-001", "cooperativity on the shimmed field maps (design value scaled by the line), median", fin["c0"]["median"], "-",
            limit=b["perf_maser_c0_range_to_accept"], comparison="within", note=f"lowest build {fin['c0']['min']:.2f}; planning value at 2 uT {b['perf_maser_c0_at_shimmed_field']}; "
            "the chain behind the design value is uncertain by a factor 5 either way, which this study does not change")
rec.require("REQ-MSR-001", "cooperativity with two catalogue plates that are not paired, lowest tenth", fin["c0"]["median"] * a_free["c0_factor"]["p10"], "-",
            limit=b["perf_maser_c0_range_to_accept"], comparison="info")

# ------------------------------------------------------------------ outputs and figures
rec.output("line_without_spread", dict(width_Hz=float(w_triplet[0]), t2star_eff_s=T2_ZERO, figure_of_merit_s=NV * T2_ZERO, c0=c0_of(T2_ZERO)))
rec.output("nominal_magnet", nominal)
rec.output("builds", stage_stats)
rec.output("line_rms_at_the_tilt_limit_over_gamma_spread", dict(median=float(np.median(ratio_tilt)), max=float(np.max(ratio_tilt))))
rec.output("observable", resolve)
rec.output("alignment", align_out)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
fg = np.linspace(-4e6, 4e6, 1601)
ex = fields[0]
for j, (s, c) in enumerate(zip(stages, ("0.6", "C0", "C3"))):
    f = voxel_freqs(ex[j])
    f = f - f.mean()
    y = sum((FW_L / 2 / math.pi) / ((fg[:, None] - f[None, :] - h * A_HF) ** 2 + (FW_L / 2) ** 2) for h in (-1, 0, 1)).mean(axis=1) / 3
    axs[0].plot(fg / MHz, y * MHz, color=c, label=f"{s.replace('_', ' ')}: {np.linalg.norm(ex[j], axis=1).std() / uT:.1f} uT rms")
axs[0].set_xlabel("offset from the line centre (MHz)")
axs[0].set_ylabel("normalised line (1/MHz)")
axs[0].set_title("One build of S15: the 14N triplet", fontsize=9)
axs[0].legend(fontsize=7)
for s, c in zip(stages, ("0.6", "C0", "C3")):
    axs[1].hist([r["c0"] for r in per_stage[s]], bins=np.linspace(0, 8.5, 35), histtype="step", color=c, label=s.replace("_", " "))
axs[1].axvline(b["perf_maser_c0_design"], color="k", ls=":", lw=0.8)
axs[1].axvline(b["perf_maser_c0_at_shimmed_field"], color="k", ls="--", lw=0.8)
axs[1].set_xlabel("cooperativity C0 (design chain, scaled by the line)")
axs[1].set_ylabel("builds")
axs[1].set_title(f"{n_build} builds; dotted 10 uT and dashed 2 uT planning values", fontsize=9)
axs[1].legend(fontsize=7)
axs[2].plot(sig / uT, w_triplet / MHz, label="central line of the triplet")
axs[2].plot(sig / uT, w_single / MHz, ls="--", label="one line alone")
axs[2].axhline(1.05 * w_triplet[0] / MHz, color="k", ls=":", lw=0.8)
axs[2].set_xlabel("rms field spread over the diamond (uT)")
axs[2].set_ylabel("FWHM (MHz)")
axs[2].set_title("What the line width shows (dotted: 5 % wider)", fontsize=9)
axs[2].legend(fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "fig_line.png", dpi=110)
rec.figure("fig_line.png")
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
fld = fields[0, stages.index("final")]
xs = np.linspace(-RANGE[0], RANGE[0], 81)
for label, e2 in (("one axis", (0.0, 0.0)), ("second plate 1 degree off", (PAIRED_MAX, 0.0)), ("second plate 3 degree off", (3 * deg, 0.0))):
    axes = [axis_of(np.zeros(2)), axis_of(np.array(e2))]
    axs[0].plot(xs / deg, [(np.mean(voxel_freqs(rot_field(fld, x, 0.0), plate=plate, axes=axes)) - (GAMMA * np.linalg.norm(fld, axis=1).mean() - D)) / MHz for x in xs], label=label)
axs[0].set_xlabel("cradle angle (degree)")
axs[0].set_ylabel("mean line frequency minus aligned value (MHz)")
axs[0].set_title("The line frequency is lowest at alignment", fontsize=9)
axs[0].legend(fontsize=7)
names = list(CASES)
pos = np.arange(len(names))
for off, (label, c) in zip((-0.2, 0.2), (("as listed (no rotation of the outer layer)", "C0"), ("10 degree set point of the rotation trim", "C1"))):
    axs[1].bar(pos + off, [align_out[f"{label}; {k}"]["tilt_of_the_worse_plate_rad"]["p95"] / deg for k in names], width=0.4, color=c, label=label)
axs[1].axhline(b["maser_tilt_max_rad"] / deg, color="k", ls="--", lw=0.8)
axs[1].set_xticks(pos)
axs[1].set_xticklabels(["one axis", "paired within 1.0 deg", "catalogue plates"], fontsize=8)
axs[1].set_ylabel("tilt of the worse plate, 95th percentile (degree)")
axs[1].set_title("After the alignment procedure (dashed: limit)", fontsize=9)
axs[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "fig_alignment.png", dpi=110)
rec.figure("fig_alignment.png")
plt.close(fig)

rec.note("Every number is from a model. Nothing has been built or measured.")
rec.note("All voxels count alike: the weighting of the gain by the microwave field and by the pump profile over the diamond is left to S13 and S14.")
rec.write()
