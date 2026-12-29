"""S22 - the chief checks of the design basis, carried into the manifest.

The design basis was issued with three checks by its chief engineer, kept as
they were run under ``studies/design_basis/_chief/``:

  c1  the imaging head as it will be built (magpylib and the imaging panel's calculator):
      field, gradient, operating points, static field, mass, assembly forces;
  c2  planning numbers of the maser stage (the gain-medium panel's library);
  c3  the document, the YAML file and the decision record agree with each other and with c1, c2.

This runner starts the three scripts again, turns what they checked into the solver checks of a
record, and writes one requirement row for each requirement the basis gives to S22
(REQ-PLT-001, -002, -004 to -007, REQ-SEQ-004, REQ-TWN-005, REQ-SYS-009), with limits taken from
``design_basis.yaml``.  It also compares the fresh output of each script with the committed one,
which shows that the committed numbers can be reproduced.

The three scripts write into their own folders.  Those folders are evidence that this runner does
not own, so it puts the committed files back, byte for byte, after reading the fresh output.

    python studies/validation/S22_chief_checks/run.py            about 4 min, 2 threads (c1)
    python studies/validation/S22_chief_checks/run.py --quick    seconds: c1 is read, not re-run

Nothing here was built or measured: every number is from a model.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vp import BASIS_PATH, ROOT, Record, basis, basis_sha256  # noqa: E402

from nv_maser import basis as package_basis  # noqa: E402

QUICK = "--quick" in sys.argv
CHIEF = ROOT / "studies" / "design_basis" / "_chief"
CHECKS = {"c1": "c1_baseline_head", "c2": "c2_maser_planning", "c3": "c3_consistency"}

# How closely the rounded values of design_basis.yaml must agree with c1: the rule of check 5 of c3.
YAML_TOLERANCE = 0.015
# How closely a second run must reproduce the committed output of a script.
REPRODUCTION_TOLERANCE = 1e-6
# Tolerance of each check that c1 and c2 make against the panel's verified numbers, by a phrase of
# the check's own description.  The reference numbers are quoted with three to five digits, so
# half a unit of the last digit bounds what agreement can be asked for.  First match wins.
TOLERANCES = (
    ("on-axis B0", 1e-4, "table quoted with five digits"),
    ("gradient (T/m)", 1e-3, "table quoted with four digits"),
    ("dipole moment", 1e-4, "verifier value quoted with five digits"),
    ("against the memo table", 5e-3, "memo table quoted with three digits"),
    ("verifier's independent search", 2e-2, "another optimiser on another pulse-length grid"),
    ("tank-shape", 1e-3, "same model, re-implemented"),
    ("relative slice width", 1e-3, "same model, re-implemented"),
    ("assembly forces", 3e-2, "memo value is for touching cubes, here 0.05 mm joints"),
    ("C0 and noise at 20 dB", 1e-2, "verifier table quoted with two to three digits"),
    ("Q_e for 20 dB", 5e-3, "verifier values quoted with three digits"),
    ("chain constant", 1e-3, "memo value quoted with three digits"),
    ("M at 0 / 10 / 25 / 119 uT", 5e-2, "memo values quoted with two digits"),
)
UNMATCHED_TOLERANCE = 1e-2


def snapshot(folder: Path) -> dict[Path, bytes]:
    return {
        path: path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def restore(folder: Path, before: dict[Path, bytes]) -> None:
    """Put the committed files of *folder* back exactly as they were."""
    for path in snapshot(folder):
        if path not in before:
            path.unlink()
    for path, data in before.items():
        if not path.is_file() or path.read_bytes() != data:
            path.write_bytes(data)


def run_check(name: str) -> tuple[int, float, dict]:
    """Run one chief script in its place; return exit code, seconds and its fresh results."""
    folder = CHIEF / CHECKS[name]
    before = snapshot(folder)
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    started = time.time()
    try:
        done = subprocess.run(
            [sys.executable, str(folder / "run.py")], cwd=ROOT, env=environment,
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        fresh = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    finally:
        restore(folder, before)
    seconds = time.time() - started
    if done.returncode != 0:
        print(done.stdout[-3000:], done.stderr[-3000:], sep="\n")
    return done.returncode, seconds, fresh


def committed(name: str) -> dict:
    return json.loads((CHIEF / CHECKS[name] / "results.json").read_text(encoding="utf-8"))


def largest_difference(fresh, stored, skip=("runtime_s",)) -> float:
    """Largest relative difference between the numbers of two results; inf if they differ in form."""
    if isinstance(stored, dict) and isinstance(fresh, dict):
        if set(stored) != set(fresh):
            return math.inf
        return max((largest_difference(fresh[k], stored[k], skip) for k in stored if k not in skip), default=0.0)
    if isinstance(stored, list) and isinstance(fresh, list):
        if len(stored) != len(fresh):
            return math.inf
        return max((largest_difference(a, b, skip) for a, b in zip(fresh, stored)), default=0.0)
    numbers = (int, float)
    if isinstance(stored, bool) or isinstance(fresh, bool) or not isinstance(stored, numbers):
        return 0.0 if fresh == stored else math.inf
    if not isinstance(fresh, numbers):
        return math.inf
    if stored == fresh:
        return 0.0
    return abs(fresh - stored) / max(abs(stored), abs(fresh))


def tolerance_for(description: str) -> tuple[float, str]:
    for phrase, tolerance, reason in TOLERANCES:
        if phrase in description:
            return tolerance, reason
    return UNMATCHED_TOLERANCE, "no rule for this check: default tolerance"


def worst(errors) -> float:
    return max(abs(e) for e in (errors if isinstance(errors, list) else [errors]))


def main() -> int:
    b = basis()
    rec = Record("S22", "Chief checks of the design basis: head as built, maser planning, consistency",
                 __file__, quick=QUICK, package="twin-basis")
    rec.solver("chief checks c1 (magpylib, imaging calculator), c2 (gain-medium library), c3",
               f"magpylib {metadata.version('magpylib')}")
    for name, folder in CHECKS.items():
        rec.input_file(CHIEF / folder / "run.py")
        rec.input_file(CHIEF / folder / "results.json")
    for document in ("docs/design-basis/DESIGN_BASIS.md", "docs/adr/ADR-035-design-basis-rebaseline.md"):
        rec.input_file(ROOT / document)

    # ── run the scripts ──────────────────────────────────────────────────────
    results, codes, seconds = {}, {}, {}
    for name in CHECKS:
        if name == "c1" and QUICK:
            results[name], codes[name], seconds[name] = committed(name), 0, 0.0
            continue
        print(f"running {name} ...", flush=True)
        codes[name], seconds[name], results[name] = run_check(name)
        print(f"  {name}: exit code {codes[name]}, {seconds[name]:.0f} s", flush=True)
    rec.input("c1 results", "committed results.json, not re-run" if QUICK else "re-run by this script",
              source="studies/design_basis/_chief/c1_baseline_head/")
    rec.output("run_time_s", {name: round(value, 1) for name, value in seconds.items()})
    rec.output("exit_codes", codes)
    c1, c2, c3 = results["c1"], results["c2"], results["c3"]

    # ── solver checks ────────────────────────────────────────────────────────
    for name in CHECKS:
        rec.validate(f"{name}: the script ran to its end (exit code)", value=codes[name], expected=0,
                     tolerance=0, relative=False, reference="exit code 0")
        if name == "c1" and QUICK:
            continue
        difference = largest_difference(results[name], committed(name))
        if name == "c3":  # its record is a list of verdicts, compared as such
            difference = 0.0 if results[name]["checks"] == committed(name)["checks"] else math.inf
        rec.validate(f"{name}: a second run reproduces the committed results.json (largest relative difference)",
                     value=difference, expected=0.0, tolerance=REPRODUCTION_TOLERANCE, relative=False,
                     reference=f"studies/design_basis/_chief/{CHECKS[name]}/results.json")
    for name, key in (("c1", "max_rel_error"), ("c2", "rel_error")):
        for row in results[name]["V_validation"]:
            tolerance, reason = tolerance_for(row["check"])
            rec.validate(f"{name}: {row['check']}", value=worst(row[key]), expected=0.0, tolerance=tolerance,
                         relative=False, reference=reason)
    failed = [check["check"] for check in c3["checks"] if not check["ok"]]
    rec.validate(f"c3: consistency checks that fail, of {len(c3['checks'])}", value=len(failed), expected=0,
                 tolerance=0, relative=False, reference="document, YAML and decision record agree")
    rec.output("c3_failed_checks", failed)
    rec.output("c3_worst_relative_difference_yaml_vs_checks", c3["worst_relative_difference_yaml_vs_checks"])

    # ── the cassette the basis builds first ──────────────────────────────────
    along, across, deep = (b[f"plate_cubes_{axis}_count"] for axis in ("along_b0", "across", "deep"))
    cassette_name = f"{along}x{across}x{deep}"
    cassette = c1["cassettes"][cassette_name]
    depths = b["plate_depth_m"]
    stations = [f"{depth * 1e3:g} mm" for depth in depths]
    rec.input("cassette", cassette_name, source="design_basis.yaml plate_cubes_*_count")
    rec.input("depth stations", depths, source="design_basis.yaml plate_depth_m")
    rec.validate("c1 computed the depth stations of the basis (largest difference in m)",
                 value=max(abs(d * 1e-3 - s) for d, s in zip(c1["conventions"]["depths_mm"], depths)),
                 expected=0.0, tolerance=1e-9, relative=False, reference="plate_depth_m")
    points = cassette["B_one_frequency_passive"]
    bring_up = cassette["B_one_frequency_passive_30W_amplifier"]

    def near(value: float) -> tuple[float, float]:
        low, high = value * (1 - YAML_TOLERANCE), value * (1 + YAML_TOLERANCE)
        return (min(low, high), max(low, high))

    # ── requirements ─────────────────────────────────────────────────────────
    rec.require("REQ-PLT-001", f"magnet mass of the {cassette_name} cassette (c1)", value=cassette["magnet_mass_kg"],
                unit="kg", limit=b["plate_mass_max_kg"], comparison="<=", key="plate_mass_max_kg")
    rec.require("REQ-PLT-001", "the same against the mass the basis states", value=cassette["magnet_mass_kg"],
                unit="kg", limit=near(b["plate_mass_kg"]), comparison="within", key="plate_mass_kg")
    rec.require("REQ-PLT-002", f"cubes in the {cassette_name} cassette that c1 computed", value=cassette["cubes"],
                unit="count", limit=(b["plate_cube_count"], b["plate_cube_count"]), comparison="within",
                key="plate_cube_count")
    rec.require("REQ-PLT-002", "cubes along B0 x across x deep of the basis", value=along * across * deep,
                unit="count", limit=(b["plate_cube_count"], b["plate_cube_count"]), comparison="within",
                key="plate_cube_count")
    face = b["plate_face_to_skin_m"]
    rec.require("REQ-PLT-004", "skin to magnet face of the stack that c1 computed",
                value=c1["conventions"]["standoff_mm"] * 1e-3, unit="m",
                limit=(face * (1 - 1e-9), face * (1 + 1e-9)), comparison="within", key="plate_face_to_skin_m")
    for index, station in enumerate(stations):
        axis = cassette["A_axis"]
        rec.require("REQ-PLT-005", f"B0 on the axis at {station} (c1) against the basis", value=axis["b0_mT"][index] * 1e-3,
                    unit="T", limit=near(b["plate_b0_on_axis_T"][index]), comparison="within", key="plate_b0_on_axis_T")
        rec.require("REQ-PLT-006", f"Larmor frequency at {station} (c1) against the basis", value=axis["f0_MHz"][index] * 1e6,
                    unit="Hz", limit=near(b["plate_larmor_Hz"][index]), comparison="within", key="plate_larmor_Hz")
        rec.require("REQ-PLT-007", f"static gradient at {station} (c1) against the basis", value=axis["grad_T_per_m"][index],
                    unit="T/m", limit=near(b["plate_gradient_T_per_m"][index]), comparison="within",
                    key="plate_gradient_T_per_m")
    derating = b["perf_derating_fraction"]
    for index, station in enumerate(stations):
        snr = points[index]["snr_rt_s"]
        rec.require("REQ-SEQ-004", f"model SNR per root second at {station} (c1) against the basis", value=snr,
                    unit="1/sqrt(s)", limit=near(b["perf_snr_per_root_second_model"][index]), comparison="within",
                    key="perf_snr_per_root_second_model")
        rec.require("REQ-SEQ-004", f"derated model SNR at {station}, 100 W, against the acceptance value",
                    value=snr * derating, unit="1/sqrt(s)", limit=b["perf_snr_per_root_second_acceptance_min"][index],
                    comparison=">=", key="perf_snr_per_root_second_acceptance_min")
        rec.require("REQ-SEQ-004", f"derated model SNR at {station}, 30 W bring-up amplifier, against its acceptance value",
                    value=bring_up[index]["snr_rt_s"] * derating, unit="1/sqrt(s)",
                    limit=b["perf_snr_per_root_second_acceptance_bring_up_amplifier_min"][index], comparison=">=",
                    key="perf_snr_per_root_second_acceptance_bring_up_amplifier_min")
        rec.require("REQ-TWN-005", f"reference SNR per root second at {station} that the twin's calculator has to reproduce",
                    value=snr, unit="1/sqrt(s)",
                    note="not judged: the package has no imaging calculator yet (work package twin-imaging-core)")
    copies_differ = int(package_basis.lf_sha256(package_basis.PACKAGE_COPY.read_bytes()) != basis_sha256())
    rec.require("REQ-SYS-009", f"consistency checks of c3 that fail, of {len(c3['checks'])}", value=len(failed),
                unit="count", limit=0, comparison="<=")
    rec.require("REQ-SYS-009", "copies of design_basis.yaml in this repository that differ from the generated file",
                value=copies_differ, unit="count", limit=0, comparison="<=")

    # ── what the bench will be compared with ─────────────────────────────────
    static = cassette["C_static_field"]
    rec.predict("T-V2", "B0 on the axis at the depth stations", [x * 1e-3 for x in cassette["A_axis"]["b0_mT"]], "T",
                tolerance=b["plate_b0_tolerance_as_built_fraction"], note="relative tolerance as built (REQ-PLT-005)")
    rec.predict("T-V2", "static gradient on the axis at the depth stations", cassette["A_axis"]["grad_T_per_m"], "T/m",
                tolerance=b["plate_gradient_tolerance_fraction"], note="relative tolerance (REQ-PLT-007)")
    rec.predict("T-V18", "magnet mass", cassette["magnet_mass_kg"], "kg", note="head mass is REQ-SYS-002")
    rec.predict("T-V3", "distance of the 0.5 mT contour along B0, across, normal",
                [static["d_0p5mT_m"][k] for k in ("along_b0", "across", "normal")], "m")
    rec.output("c1_snr_per_root_second", [point["snr_rt_s"] for point in points])
    rec.output("c1_b0_on_axis_T", [x * 1e-3 for x in cassette["A_axis"]["b0_mT"]])
    rec.output("c2_planning_rows", len(c2["planning_table"]))
    rec.output("basis_file", BASIS_PATH.relative_to(ROOT).as_posix())
    rec.note("Evidence class of every number: model. c1 uses magpylib and the imaging panel's calculator, "
             "c2 the gain-medium panel's library; both are study code under studies/design_basis/. "
             "Nothing was built or measured.")
    rec.note("The requirement rows compare c1 with the values and limits of design_basis.yaml. They do not "
             "show that a built plate reaches them: that is S01 (as-built tolerances) and the bench test T-V2.")
    rec.note("REQ-TWN-005 is recorded and not judged: it asks the twin's own calculator to reproduce the c1 "
             "table, and the package has no imaging calculator yet.")
    if QUICK:
        rec.note("Quick run: c1 was read from its committed results.json and not re-run.")
    rec.write()
    return 0  # the record is written; `python -m nv_maser.results check S22` judges it


if __name__ == "__main__":
    sys.exit(main())
