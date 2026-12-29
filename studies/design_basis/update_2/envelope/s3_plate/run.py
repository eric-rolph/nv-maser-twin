"""Update 2, envelope, simulation 3: the plate as built. Can the gradient tolerance at the shallow station become a
calibration rule with a measured map?

    python studies/design_basis/update_2/envelope/s3_plate/run.py            about 8 min, one thread
    python studies/design_basis/update_2/envelope/s3_plate/run.py --quick    30 plates of one class, under 60 s
    python studies/design_basis/update_2/envelope/s3_plate/run.py --check    full run compared with results.json

Model: the as-built plates of validation study S01 (its sampler and its magnetostatic solver with permeable
cubes, imported from the study folder; same seed, so plate i here is plate i there).  For every plate the
field on the axis around each depth station is "measured" by a simulated Hall probe on a stage, and the
station frequency, the depth label and the slice thickness are taken (a) from the table of the basis, (b) from
the table times one scale factor, (c) from the measured map, (d) from the map tied to the NMR frequency of a
thin reference layer at a known depth.  Everything here is a model; nothing was built or measured.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _common as C  # noqa: E402

rec = C.Record("U2-ENV-s3", "Plate as built: gradient tolerance at the shallow station as a calibration rule", __file__, seed=20261229)
QUICK = rec.quick
b, src = C.reissue_basis()
rec.source("design basis, re-issue", src)
S01 = C.ROOT / "studies" / "validation" / "S01_plate_as_built"
sys.path.insert(0, str(S01.parent))
sys.path.insert(0, str(S01))
_spec = importlib.util.spec_from_file_location("s01run", S01 / "run.py")
s01 = importlib.util.module_from_spec(_spec)
sys.modules["s01run"] = s01
_spec.loader.exec_module(s01)                      # defines the sampler; its main() is not called
pl = s01.pl
rec.source("S01 sampler and solver", dict(folder="studies/validation/S01_plate_as_built", sha256={f: C.sha256_file(S01 / f) for f in ("run.py", "platelib.py", "results.json")}))
import json  # noqa: E402

s01_res = json.loads((S01 / "results.json").read_text(encoding="utf-8"))["outputs"]
MM = 1e-3
DEPTHS = np.array(b["plate_depth_m"])
N = 30 if QUICK else 300
OFF = np.array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]) * MM      # stage positions about a station
STEP = 5e-5
MAP = dict(stage_datum_m=0.05 * MM, stage_repeat_m=0.01 * MM, probe_gain_fraction=0.002, probe_noise_T=10e-6, reference_layer_position_m=0.05 * MM)
rec.input("simulated map: stage datum against the cover plane, stage repeatability, Hall probe gain error, probe noise, position of the NMR reference layer (all uniform, +- the value)", MAP,
          "E: class values of a bench stage and a calibrated transverse Hall probe; no data sheet opened: UNVERIFIED, each bracketed below")
LIMIT_DEPTH = 0.1 * MM
LIMIT_SLICE = b["plate_gradient_tolerance_fraction"]
rec.input("limits: depth of the slice against its label m; slice thickness against its stated value, fraction", [LIMIT_DEPTH, LIMIT_SLICE],
          "the 0.1 mm of T-V12 (the only depth tolerance of the basis); plate_gradient_tolerance_fraction, the intent of REQ-PLT-007 (kHz per mm known to 5 %)")
rec.input("plates per class", N, "this study; S01 ran 2000 per class with the same seed and sampler")

ref = s01.nominal_reference(2)
B_NOM, G_NOM = ref["b0"], np.abs(ref["g"])
table = np.array(s01_res["nominal_table_real_material"]["b0_mT"]) * 1e-3 if "b0_mT" in s01_res["nominal_table_real_material"] else None
if table is not None:
    rec.validate("nominal plate on the grid of the Monte Carlo (2 cells per edge) against the converged table of S01, B0 at the four stations (largest relative difference)",
                 1.0 + float(np.max(np.abs(B_NOM / table - 1))), 1.0, 2e-3, "S01 results.json, nominal_table_real_material")
rec.validate("nominal plate with real material against the table of the basis, B0 at the four stations (largest relative difference; S01 finds -0.19 to -0.28 %)",
             1.0 + float(np.max(np.abs(B_NOM / np.array(b["plate_b0_on_axis_T"]) - 1))), 1.0, 5e-3, "design_basis.yaml, plate_b0_on_axis_T")
pts = np.zeros((len(DEPTHS) * (len(OFF) + 2), 3))
zz = np.concatenate([np.concatenate([d + OFF, [d + STEP, d - STEP]]) for d in DEPTHS])
pts[:, 2] = zz


def one_plate(i, cls, rng, mp):
    c, h, e, mr, _ = s01.sample_plate(i, cls)
    cells = pl.solve(pl.subdivide(c, h, e, mr, 2), s01.CHI_PAR, s01.CHI_PERP)
    bb = np.linalg.norm(pl.bfield(pts, cells), axis=1).reshape(len(DEPTHS), -1)
    b_true = bb[:, 3]
    g_true = np.abs(bb[:, -2] - bb[:, -1]) / (2 * STEP)
    scale = float(np.sum(b_true * B_NOM) / np.sum(B_NOM**2))
    gain = 1.0 + rng.uniform(-1, 1) * mp["probe_gain_fraction"]
    datum = rng.uniform(-1, 1) * mp["stage_datum_m"]
    ref_pos = rng.uniform(-1, 1) * mp["reference_layer_position_m"]
    out = dict(b_dev=b_true / B_NOM - 1, g_dev=g_true / G_NOM - 1, dz_table=(B_NOM - b_true) / g_true, dz_scale=(scale * B_NOM - b_true) / g_true,
               g_scale=scale * G_NOM / g_true - 1, dz_map=np.zeros(4), dz_ref=np.zeros(4), g_map=np.zeros(4))
    for k in range(len(DEPTHS)):
        true_fit = np.polyfit(OFF, bb[k, :len(OFF)], 4)                           # the true field about the station as a smooth function
        z_err = datum + rng.uniform(-1, 1, len(OFF)) * mp["stage_repeat_m"]
        meas = gain * np.polyval(true_fit, OFF + z_err) + rng.uniform(-1, 1, len(OFF)) * mp["probe_noise_T"]
        fit = np.polyfit(OFF, meas, 2)                                             # what the builder fits to the map
        b_map, g_map = fit[2], abs(fit[1])
        out["dz_map"][k] = (b_map - b_true[k]) / g_true[k]
        out["g_map"][k] = g_map / g_true[k] - 1
        # tied to NMR: the frequency of a thin layer at a known depth (the station depth) fixes the absolute value of the map there;
        # what remains is the position of that layer
        out["dz_ref"][k] = ref_pos
    return out


def p95(a):
    return np.percentile(np.abs(np.array(a)), 95, axis=0)


def run_class(name, cls, mp, n=N, tag=0):
    rng = np.random.default_rng([20261229, 7, tag])
    rows = [one_plate(i, cls, rng, mp) for i in range(n)]
    col = lambda k: [r[k] for r in rows]                                           # noqa: E731
    return dict(plates=n,
                gradient_deviation_p95_percent=(100 * p95(col("g_dev"))).tolist(), b0_deviation_p95_percent=(100 * p95(col("b_dev"))).tolist(),
                depth_error_p95_mm={"table of the basis": (p95(col("dz_table")) / MM).tolist(), "table times one scale factor": (p95(col("dz_scale")) / MM).tolist(),
                                    "measured map (Hall probe on a stage)": (p95(col("dz_map")) / MM).tolist(),
                                    "map tied to the NMR frequency of a reference layer": (p95(col("dz_ref")) / MM).tolist()},
                slice_thickness_error_p95_percent={"gradient of the table": (100 * p95(col("g_dev"))).tolist(), "gradient of the table times the scale factor": (100 * p95(col("g_scale"))).tolist(),
                                                   "gradient of the measured map": (100 * p95(col("g_map"))).tolist()})


classes = s01.tolerance_classes()
names = ["sorted"] if QUICK else ["as bought", "sorted", "sorted, placed by measurement"]
R = {}
for name in names:
    R[name] = run_class(name, classes[name], MAP)
    r = R[name]
    rec.say(f"  {name}: gradient deviation p95 {np.round(r['gradient_deviation_p95_percent'], 1)} %; depth error map {np.round(r['depth_error_p95_mm']['measured map (Hall probe on a stage)'], 3)} mm, "
            f"tied to NMR {np.round(r['depth_error_p95_mm']['map tied to the NMR frequency of a reference layer'], 3)} mm; slice error map {np.round(r['slice_thickness_error_p95_percent']['gradient of the measured map'], 2)} %")
rec.output("classes", R)
mc = s01_res["monte_carlo"]
for name in names:
    if name in mc and "gradient_abs_deviation_p95_percent" in mc[name]:
        rec.validate(f"cubes {name}: 95th percentile of the gradient deviation at 5 mm from {N} plates against the {mc[name]['plates']} plates of S01 (percent; same sampler, fewer plates)",
                     R[name]["gradient_deviation_p95_percent"][0], mc[name]["gradient_abs_deviation_p95_percent"][0], 0.25 if QUICK else 0.15, "S01 results.json, monte_carlo")
# closed form for the map error: a gain error e moves the depth label by e B / G
k0 = "sorted"
cf = MAP["probe_gain_fraction"] * B_NOM / G_NOM
only_gain = run_class(k0, classes[k0], dict(MAP, stage_datum_m=0.0, stage_repeat_m=0.0, probe_noise_T=0.0), n=min(N, 60), tag=1)
rec.validate("map with a gain error only: 95th percentile of the depth error at 5 mm against the closed form 0.95 x gain x B0 / G (mm)",
             only_gain["depth_error_p95_mm"]["measured map (Hall probe on a stage)"][0], 0.95 * cf[0] / MM, 0.12, "uniform error: the 95th percentile of |u| is 0.95 of its limit; B0 / G of the nominal plate")
rec.output("depth_error_per_gain_error_closed_form_mm", (cf / MM).tolist())
# bracket of the map accuracy (class sorted)
if not QUICK:
    BR = {"probe gain 0.1 %": dict(MAP, probe_gain_fraction=0.001), "probe gain 0.5 %": dict(MAP, probe_gain_fraction=0.005),
          "stage datum 0.02 mm": dict(MAP, stage_datum_m=0.02 * MM), "stage datum 0.10 mm": dict(MAP, stage_datum_m=0.10 * MM),
          "probe noise 50 uT": dict(MAP, probe_noise_T=50e-6), "stage repeatability 0.03 mm": dict(MAP, stage_repeat_m=0.03 * MM)}
    out = {}
    for tag, (name, mp) in enumerate(BR.items(), start=2):
        r = run_class(k0, classes[k0], mp, n=100, tag=tag)
        out[name] = dict(depth_error_map_p95_mm=r["depth_error_p95_mm"]["measured map (Hall probe on a stage)"], slice_thickness_error_map_p95_percent=r["slice_thickness_error_p95_percent"]["gradient of the measured map"])
        rec.say(f"  bracket {name}: depth {np.round(out[name]['depth_error_map_p95_mm'], 3)} mm; slice {np.round(out[name]['slice_thickness_error_map_p95_percent'], 2)} %")
    rec.output("bracket_of_the_map_accuracy_sorted_cubes", out)
# verdicts
v = R[k0]
verdict = {
    "depth within 0.1 mm with the table of the basis": bool(max(v["depth_error_p95_mm"]["table of the basis"]) <= LIMIT_DEPTH / MM),
    "depth within 0.1 mm with the table times one scale factor": bool(max(v["depth_error_p95_mm"]["table times one scale factor"]) <= LIMIT_DEPTH / MM),
    "depth within 0.1 mm with the Hall map alone": bool(max(v["depth_error_p95_mm"]["measured map (Hall probe on a stage)"]) <= LIMIT_DEPTH / MM),
    "depth within 0.1 mm with the map tied to the NMR reference layer": bool(max(v["depth_error_p95_mm"]["map tied to the NMR frequency of a reference layer"]) <= LIMIT_DEPTH / MM),
    "slice thickness within 5 % with the gradient of the table": bool(max(v["slice_thickness_error_p95_percent"]["gradient of the table"]) <= 100 * LIMIT_SLICE),
    "slice thickness within 5 % with the gradient of the measured map": bool(max(v["slice_thickness_error_p95_percent"]["gradient of the measured map"]) <= 100 * LIMIT_SLICE),
}
rec.output("verdicts_sorted_cubes", verdict)
rec.validate("the calibration rule holds its two limits for sorted cubes: depth with the NMR-tied map and slice thickness with the gradient of the map (1 when both hold)",
             float(verdict["depth within 0.1 mm with the map tied to the NMR reference layer"] and verdict["slice thickness within 5 % with the gradient of the measured map"]), 1.0, 0.0,
             "limits listed in the inputs", relative=False)
sys.exit(rec.write())
