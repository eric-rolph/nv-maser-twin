"""S22 - the chief checks of the design basis, carried into the manifest.

The design basis was issued with three checks by its chief engineer, kept as
they were run under ``studies/design_basis/_chief/``:

  c1  the imaging head as it will be built (magpylib and the imaging panel's calculator):
      field, gradient, operating points, static field, mass, assembly forces;
  c2  planning numbers of the maser stage (the gain-medium panel's library);
  c3  the document, the YAML file and the decision record agree with each other and with c1, c2.

This runner starts the three scripts again, turns what they checked into the solver checks of a
record, and writes the requirement rows of the requirements the basis gives to S22.  Since the
re-issue DB-2026-12-29-R1 these are REQ-SYS-009 (consistency), REQ-TWN-003 (the pinned benchmarks
that c2 supplies, with limits taken from ``design_basis.yaml``) and REQ-TWN-005 (the c1 table the
twin's calculator has to reproduce; recorded, not judged).  The requirements of the plate and of the
acceptance SNR no longer rest on S22; the comparison of c1 with the values the basis took from it
stays, as solver checks.  The runner also compares the fresh output of each script with the
committed one, which shows that the committed numbers can be reproduced.

The three scripts write into their own folders.  Those folders are evidence that this runner does
not own, so it puts the committed files back, byte for byte, after reading the fresh output, and
removes what a script left elsewhere under ``studies/design_basis/`` (a cache of c1).

Each script is started in a process of its own that also reports which modules it loaded.  The
study libraries among them (the imaging panel's calculator, the gain-medium library, the generator
of the basis) are inputs of the record: when one changes, the record is stale.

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
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vp import BASIS_PATH, ROOT, Record, basis, basis_sha256  # noqa: E402

from nv_maser import basis as package_basis  # noqa: E402

QUICK = "--quick" in sys.argv
DESIGN_BASIS_STUDIES = ROOT / "studies" / "design_basis"
CHIEF = DESIGN_BASIS_STUDIES / "_chief"
CHECKS = {"c1": "c1_baseline_head", "c2": "c2_maser_planning", "c3": "c3_consistency"}

# How closely the rounded values of design_basis.yaml must agree with c1: the rule of check 5 of c3.
YAML_TOLERANCE = 0.015
# How closely a second run must reproduce the committed output of a script.
REPRODUCTION_TOLERANCE = 1e-6
# Tolerance of each check that c1 and c2 make against the panel's verified numbers, by a phrase of
# the check's own description.  The reference numbers are quoted with three to five digits, so
# half a unit of the last digit bounds what agreement can be asked for.  First match wins.
# The first, fourth and fifth are the acceptance thresholds of this item (field table, SNR against
# the memo, SNR against the verifier); tests/results/test_committed_records.py pins them.
TOLERANCES = (
    # two rows that a more general phrase below would also match
    ("against the independent simulation of the second verification", 2e-3, "an independent time-domain simulation, quoted with four digits"),
    ("0.5 mT distance", 3e-3, "contour distances, skin field and moment quoted with three to five digits"),
    # field, SNR and tank-shape model (first issue; the first, fourth and fifth are pinned by the tests)
    ("on-axis B0", 6e-5, "the work order's threshold; of the order of half a unit of the last digit of the "
                         "verifier's table (0.005 mT in 64 to 98 mT: 5e-5 to 8e-5)"),
    ("as designed: gradient (T/m)", 1e-6, "closed form of the second verification, quoted with eleven digits"),
    ("gradient (T/m)", 1e-3, "table quoted with four digits"),
    ("dipole moment", 1e-4, "verifier value quoted with five digits"),
    ("against the memo table", 2.5e-3, "memo table quoted with three digits: 0.25 % (the work order's 0.23 % is "
                                       "the observed 0.2301 % rounded down)"),
    ("verifier's independent search", 1.3e-2, "another optimiser on another pulse-length grid: the 1.3 % that the "
                                              "basis states for REQ-SEQ-004"),
    ("tank-shape", 1e-3, "same model, re-implemented"),
    ("relative slice width", 1e-3, "same model, re-implemented"),
    # c1 of the re-issue: coil, SNR chain and train decay against the second verification
    ("35 um foil over thick copper", 1e-2, "network ratio against a plane-wave closed form: a coil of five turns is not a plane wave"),
    ("change of the filament B1", 1e-3, "the same filaments in two stacks, quoted with ten digits"),
    ("like for like at the protocol of the second verification", 3e-2, "an independent chain with Monte Carlo trains in the 3D window"),
    ("echo spacing that follows from pulse", 1e-4, "arithmetic of one rule, quoted with nine digits"),
    ("train decay time of muscle", 1.5e-2, "explicit trains quoted with three digits"),
    ("train decay time of free fluid", 4e-2, "explicit trains quoted with three digits; one diffusion factor for three cassettes"),
    ("ratio fluid over muscle", 5e-2, "ratio of the two rows above, one pair of factors for three cassettes"),
    # c1 of the re-issue: forces, gradient coils, static field
    ("cuboid force, dipole limit", 1e-5, "closed form; the next multipole term at 0.3 m is of the order of 3e-6"),
    ("cuboid force against magpylib", 1e-3, "independent numerical method with 12 cells per edge"),
    ("long straight wire", 1e-6, "closed form; a segment of 100 m"),
    ("efficiency with the coil in the plane 6.4 mm", 5e-3, "verifier values quoted with three digits"),
    ("Gy efficiency, the same", 5e-3, "verifier values quoted with three to four digits"),
    ("resistance of the Gx and Gy coils", 1e-3, "verifier values quoted with three to four digits"),
    ("largest switched field on the skin plane", 2e-3, "verifier values quoted with four digits; grid of 0.05 mm"),
    ("r.m.s. current of one gradient pulse", 1e-4, "hand value with five digits"),
    ("opening of the acquisition window", 2e-4, "hand value with five digits"),
    ("largest force on a cube; sideways force", 5e-3, "closed forms of the verifier quoted with three to four digits"),
    ("against the system memo (108", 5e-2, "memo values for touching cubes on a coarse mesh; here joints of 0.05 mm, closed form"),
    ("pull to steel", 6e-3, "verifier values quoted with three digits"),
    ("walls for 400 mT", 5e-3, "verifier values quoted with three to four digits"),
    # c1 of the re-issue: the small formulas, called with the inputs of the verifiers
    ("local 10 g SAR per watt", 3e-2, "verifier values quoted with three digits, for a coil resistance that differs by up to 2 %"),
    ("transmit branch open (kHz above", 2e-2, "verifier values quoted with three digits"),
    ("the same with the series capacitor grounded", 4e-2, "verifier values quoted with two digits (4.4 to 4.9 kHz)"),
    ("capacitive current in a pulse without screen", 2e-2, "verifier values quoted with three digits"),
    ("receiver estimates on the corrected coil", 1e-2, "verifier values quoted with three digits"),
    ("SNR factor of the receive state", 5e-3, "one value of the verifier for four stations, quoted with three digits"),
    ("impedance at the feed of the tank", 1e-6, "closed form"),
    ("average RF power with the excitation pulse over the calculator's", 1e-9, "closed form"),
    ("largest average RF power of the protocols with the excitation pulse", 1e-12, "no excess above the hardware limit"),
    # c2: planning numbers of the maser stage
    ("C0 and noise at 20 dB", 1e-2, "verifier table quoted with two to three digits"),
    ("external Q for 20 dB, for 10 dB, and the oscillation limit", 2e-3, "verifier values quoted with three digits"),
    ("chain constant", 1e-3, "memo value quoted with three digits"),
    ("figure of merit at 0 / 10 / 25 / 119 uT", 5e-2, "memo values quoted with two digits"),
    ("bandwidth at 20 dB with the Voigt triplet", 2e-3, "independent code of the verifier, quoted with four digits"),
    ("the same at 10 dB", 2e-3, "independent code of the verifier, quoted with four digits"),
    ("line model of the first issue (one Lorentzian", 1e-9, "the same code on the same inputs"),
    ("exact-line width in the limit of one Lorentzian", 1e-6, "closed limit"),
    ("at the bath of the heat model", 1e-2, "verifier values quoted to the kelvin"),
    ("conservative rate set: bandwidth at 20 dB", 2e-3, "independent code of the verifier, quoted with three to four digits"),
    ("width at -1 dB", 2e-2, "verifier values quoted to the kilohertz"),
    ("external Q for 20 dB at C0 = 1.5 and 28", 2e-3, "verifier values quoted with three to four digits"),
    ("C0 served at 20 dB by an external Q of 850", 3e-3, "verifier values quoted with three to four digits"),
    ("heat path, 1.26 W", 1e-3, "verifier values quoted with four to five digits"),
    ("heat path, 1.72 W", 1e-3, "verifier values quoted with four digits"),
    ("room limit for 320 K", 2e-3, "verifier values quoted with three digits"),
    ("hand network of the can-to-air path", 5e-3, "verifier value quoted with three digits"),
    ("T1 at 320 K", 2e-3, "verifier value quoted with four digits"),
    ("swept radius at 4 degrees", 1e-3, "verifier values quoted with four digits"),
    ("mechanical trim about the 10 degree set point", 3e-3, "verifier values quoted with three digits"),
    ("laser power through a 7 mm aperture", 1e-3, "verifier values quoted with four digits"),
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


# Runs a script as `python script` does (argv, sys.path[0], __main__) and then writes down the
# modules it loaded and the versions of the numerical libraries among them.
PROBE = """
import json, os, runpy, sys
script, report = sys.argv[1], sys.argv[2]
sys.argv = [script]
sys.path[0] = os.path.dirname(script)
code = 0
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as stop:
    code = stop.code
finally:
    names = ("numpy", "scipy", "magpylib", "matplotlib", "yaml")
    loaded = {
        "files": sorted({m.__file__ for m in list(sys.modules.values()) if getattr(m, "__file__", None)}),
        "versions": {n: str(getattr(sys.modules[n], "__version__", "?")) for n in names if n in sys.modules},
    }
    with open(report, "w", encoding="utf-8") as out:
        json.dump(loaded, out)
sys.exit(code)
"""


def run_script(script: Path, cwd: Path) -> tuple[int, list[Path], dict[str, str], str]:
    """Run *script* in its own process; return exit code, the Python files it loaded (itself
    excluded), the versions of the numerical libraries it imported, and the end of its output."""
    script = script.resolve()
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory() as scratch:
        report = Path(scratch) / "loaded.json"
        done = subprocess.run(
            [sys.executable, "-c", PROBE, str(script), str(report)], cwd=cwd, env=environment,
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        loaded = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {"files": [], "versions": {}}
    files = [Path(name).resolve() for name in loaded["files"] if name.endswith(".py")]
    output = done.stdout[-3000:] + "\n" + done.stderr[-3000:]
    return done.returncode, [file for file in files if file != script], loaded["versions"], output


def run_check(name: str) -> tuple[int, float, dict, list[Path], dict[str, str]]:
    """Run one chief script in its place; return exit code, seconds, its fresh results, the
    study modules it loaded and the library versions it ran on."""
    folder = CHIEF / CHECKS[name]
    before = snapshot(folder)
    started = time.time()
    try:
        code, loaded, versions, output = run_script(folder / "run.py", cwd=ROOT)
        fresh = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    finally:
        restore(folder, before)
    seconds = time.time() - started
    if code != 0:
        print(output)
    studies = (ROOT / "studies").resolve()
    return code, seconds, fresh, [file for file in loaded if studies in file.parents], versions


def listing(folder: Path) -> set[Path]:
    """Every file below *folder*, caches of the interpreter aside."""
    return {path for path in folder.rglob("*") if path.is_file() and "__pycache__" not in path.parts}


def remove_new_files(folder: Path, before: set[Path]) -> list[str]:
    """Delete the files below *folder* that were not there *before*, and the folders that held
    nothing else; return their names relative to *folder*."""
    new = sorted(listing(folder) - before)
    for path in new:
        path.unlink()
    for parent in sorted({parent for path in new for parent in path.parents if folder in parent.parents}, reverse=True):
        if not any(parent.iterdir()):
            parent.rmdir()
    return [path.relative_to(folder).as_posix() for path in new]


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


def fill(rec: Record, b: dict, results: dict, codes: dict, differences: dict, copies_differ: int) -> list[str]:
    """Write the solver checks, the requirement rows and the bench predictions of the record.

    *results* are the outputs of c1, c2 and c3; *codes* their exit codes; *differences* the largest
    relative difference of each fresh output from the committed one (a script that was not run
    again has no entry); *copies_differ* is 1 when the package copy of design_basis.yaml is not the
    generated file.  Returns the consistency checks of c3 that fail.
    """
    c1, c3 = results["c1"], results["c3"]

    # ── solver checks ────────────────────────────────────────────────────────
    for name in CHECKS:
        rec.validate(f"{name}: the script ran to its end (exit code)", value=codes[name], expected=0,
                     tolerance=0, relative=False, reference="exit code 0")
        if name not in differences:
            continue
        rec.validate(f"{name}: a second run reproduces the committed results.json (largest relative difference)",
                     value=differences[name], expected=0.0, tolerance=REPRODUCTION_TOLERANCE, relative=False,
                     reference=f"studies/design_basis/_chief/{CHECKS[name]}/results.json")
    for name in ("c1", "c2"):
        for row in results[name]["V_validation"]:
            tolerance, reason = tolerance_for(row["check"])
            rec.validate(f"{name}: {row['check']}", value=worst(row["max_rel_error"]), expected=0.0, tolerance=tolerance,
                         relative=False, reference=reason)
    failed = [check["check"] for check in c3["checks"] if not check["ok"]]
    rec.validate(f"c3: consistency checks that fail, of {len(c3['checks'])}", value=len(failed), expected=0,
                 tolerance=0, relative=False, reference="document, YAML and decision record agree")

    # ── the cassette the basis builds first ──────────────────────────────────
    along, across, deep = (b[f"plate_cubes_{axis}_count"] for axis in ("along_b0", "across", "deep"))
    cassette_name = f"{along}x{across}x{deep}"
    cassette = c1["cassettes"][cassette_name]
    depths = b["plate_depth_m"]
    stations = [f"{depth * 1e3:g} mm" for depth in depths]
    rec.validate("c1 computed the depth stations of the basis (largest difference in m)",
                 value=max(abs(d * 1e-3 - s) for d, s in zip(c1["conventions"]["depths_mm"], depths)),
                 expected=0.0, tolerance=1e-9, relative=False, reference="plate_depth_m")
    points = cassette["B_one_frequency_passive"]
    bring_up = cassette["B_one_frequency_passive_30W_amplifier"]

    # ── c1 against the values the basis took from it (solver checks: no requirement rests on them here) ──
    def off(value: float, stated: float) -> float:
        return abs(value - stated) / abs(stated)

    rec.validate(f"c1 against the basis: magnet mass of the {cassette_name} cassette (relative difference)",
                 value=off(cassette["magnet_mass_kg"], b["plate_mass_kg"]), expected=0.0, tolerance=YAML_TOLERANCE,
                 relative=False, reference="plate_mass_kg")
    rec.validate(f"c1 against the basis: cubes in the {cassette_name} cassette less plate_cube_count",
                 value=cassette["cubes"] - b["plate_cube_count"], expected=0, tolerance=0, relative=False,
                 reference="plate_cube_count")
    rec.validate("c1 against the basis: skin to magnet face of the stack that c1 computed (difference in m)",
                 value=abs(c1["conventions"]["standoff_mm"] * 1e-3 - b["plate_face_to_skin_m"]), expected=0.0,
                 tolerance=1e-9, relative=False, reference="plate_face_to_skin_m")
    axis = cassette["A_axis"]
    derating = b["perf_derating_fraction"]
    for index, station in enumerate(stations):
        for what, value, key in (
            ("B0 on the axis", axis["b0_mT"][index] * 1e-3, "plate_b0_on_axis_T"),
            ("Larmor frequency", axis["f0_MHz"][index] * 1e6, "plate_larmor_Hz"),
            ("static gradient", axis["grad_T_per_m"][index], "plate_gradient_T_per_m"),
            ("model SNR per root second", points[index]["snr_rt_s"], "perf_snr_per_root_second_model"),
        ):
            rec.validate(f"c1 against the basis: {what} at {station} (relative difference)", value=off(value, b[key][index]),
                         expected=0.0, tolerance=YAML_TOLERANCE, relative=False, reference=key)
        for what, rows, key in (
            ("100 W", points, "perf_snr_per_root_second_acceptance_min"),
            ("30 W bring-up amplifier", bring_up, "perf_snr_per_root_second_acceptance_bring_up_amplifier_min"),
        ):
            short = max(0.0, b[key][index] - rows[index]["snr_rt_s"] * derating) / b[key][index]
            rec.validate(f"c1 against the basis: shortfall of the derated model SNR at {station}, {what}, below its acceptance value",
                         value=short, expected=0.0, tolerance=0, relative=False, reference=key)

    # ── requirements ─────────────────────────────────────────────────────────
    c2 = results["c2"]
    design = next(row for row in c2["planning_table"]
                  if (row["Q0"], row["sigma_uT"], row["pump_per_s"], row["pump_model"]) == (b["res_q0_planning"][0], 10.0, 1000.0, "central"))
    benchmark = b["twn_benchmark_tolerance_fraction"]

    def within(stated: float, tolerance: float) -> tuple[float, float]:
        low, high = stated * (1 - tolerance), stated * (1 + tolerance)
        return (min(low, high), max(low, high))

    rec.require("REQ-TWN-003", "chain constant of c2 (per ppm us) against the pinned benchmark", value=c2["K_M_per_ppm_us"],
                unit="1/(ppm us)", limit=within(b["twn_benchmark_chain_constant"], benchmark), comparison="within",
                key="twn_benchmark_chain_constant")
    rec.require("REQ-TWN-003", "field for the maser frequency (c2) against the basis", value=c2["relations"]["field_for_the_maser_frequency_T"],
                unit="T", limit=within(b["maser_b0_T"], benchmark), comparison="within", key="maser_b0_T")
    rec.require("REQ-TWN-003", "level-crossing field (c2) against the basis", value=c2["relations"]["crossing_field_T"],
                unit="T", limit=within(b["const_nv_ground_state_crossing_T"], benchmark), comparison="within",
                key="const_nv_ground_state_crossing_T")
    for what, field, factor, unit, key in (
        ("cooperativity", "C0", 1.0, "1", "perf_maser_c0_design"),
        ("noise temperature at 20 dB", "T_noise_20dB_K", 1.0, "K", "perf_maser_noise_at_20dB_design_K"),
        ("external Q for 20 dB", "Qe_20dB", 1.0, "1", "perf_maser_external_q_design"),
    ):
        rec.require("REQ-TWN-003", f"design row of the planning table with the exact line (c2): {what}, against the basis",
                    value=design[field] * factor, unit=unit, limit=within(b[key], YAML_TOLERANCE), comparison="within", key=key)
    for index, station in enumerate(stations):
        rec.require("REQ-TWN-005", f"reference SNR per root second at {station} that the twin's calculator has to reproduce",
                    value=points[index]["snr_rt_s"], unit="1/sqrt(s)",
                    note="not judged: the package has no imaging calculator yet (work package twin-imaging-core)")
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
    return failed


def main() -> int:
    b = basis()
    rec = Record("S22", "Chief checks of the design basis: head as built, maser planning, consistency",
                 __file__, quick=QUICK, package="twin-basis")
    for folder in CHECKS.values():
        rec.input_file(CHIEF / folder / "run.py")
        rec.input_file(CHIEF / folder / "results.json")
    for document in ("docs/design-basis/DESIGN_BASIS.md", "docs/adr/ADR-035-design-basis-rebaseline.md"):
        rec.input_file(ROOT / document)
    rec.input_file(package_basis.PACKAGE_COPY)

    # ── run the scripts ──────────────────────────────────────────────────────
    results, codes, seconds, differences, versions = {}, {}, {}, {}, {}
    there_before = listing(DESIGN_BASIS_STUDIES)
    caches = sorted(path.relative_to(ROOT).as_posix() for path in there_before
                    if "out" in path.relative_to(DESIGN_BASIS_STUDIES).parts[:-1])
    try:
        for name in CHECKS:
            if name == "c1" and QUICK:
                results[name], codes[name], seconds[name] = committed(name), 0, 0.0
                continue
            print(f"running {name} ...", flush=True)
            codes[name], seconds[name], results[name], libraries, ran_on = run_check(name)
            print(f"  {name}: exit code {codes[name]}, {seconds[name]:.0f} s", flush=True)
            for library in libraries:
                rec.input_file(library)
            versions.update(ran_on)
            differences[name] = largest_difference(results[name], committed(name))
            if name == "c3":  # its record is a list of verdicts, compared as such
                differences[name] = 0.0 if results[name]["checks"] == committed(name)["checks"] else math.inf
    finally:
        left_behind = remove_new_files(DESIGN_BASIS_STUDIES, there_before)
    for library, version in sorted(versions.items()):
        rec.version(library, version)
    rec.solver("chief checks c1 (magpylib, imaging calculator), c2 (gain-medium library), c3",
               f"magpylib {versions.get('magpylib', 'not loaded: c1 was not run')}")
    rec.input("c1 results", "committed results.json, not re-run" if QUICK else "re-run by this script",
              source="studies/design_basis/_chief/c1_baseline_head/")
    rec.input("caches of the chief scripts",
              (f"present before the run and used: {caches}" if caches else "none before the run")
              + (f"; written by the run and removed after it: {left_behind}" if left_behind else ""),
              source="folders named out/ under studies/design_basis/ (not committed)")
    along, across, deep = (b[f"plate_cubes_{axis}_count"] for axis in ("along_b0", "across", "deep"))
    rec.input("cassette", f"{along}x{across}x{deep}", source="design_basis.yaml plate_cubes_*_count")
    rec.input("depth stations", b["plate_depth_m"], source="design_basis.yaml plate_depth_m")
    rec.output("run_time_s", {name: round(value, 1) for name, value in seconds.items()})
    rec.output("exit_codes", codes)

    copies_differ = int(package_basis.lf_sha256(package_basis.PACKAGE_COPY.read_bytes()) != basis_sha256())
    failed = fill(rec, b, results, codes, differences, copies_differ)

    c1, c2, c3 = results["c1"], results["c2"], results["c3"]
    cassette = c1["cassettes"][f"{along}x{across}x{deep}"]
    rec.output("c3_failed_checks", failed)
    rec.output("c3_checks_run", c3["checks_run"])
    rec.output("c3_values_by_source", c3["values_by_source"])
    rec.output("c1_snr_per_root_second", [point["snr_rt_s"] for point in cassette["B_one_frequency_passive"]])
    rec.output("c1_b0_on_axis_T", [x * 1e-3 for x in cassette["A_axis"]["b0_mT"]])
    rec.output("c2_planning_rows", len(c2["planning_table"]))
    rec.output("basis_file", BASIS_PATH.relative_to(ROOT).as_posix())
    rec.note("Evidence class: model, with one exception. c1 uses magpylib and the imaging panel's calculator, "
             "c2 the gain-medium panel's library; both are study code under studies/design_basis/. The exception "
             f"is the magnet mass: {cassette['cubes']} times the mass of one cube as a vendor states it, quoted in "
             "the system memo (literature, not opened here). Nothing was built or measured.")
    rec.note("The requirement rows compare c1 with the values and limits of design_basis.yaml. They do not "
             "show that a built plate reaches them: that is S01 (as-built tolerances) and the bench test T-V2.")
    rec.note("REQ-TWN-005 is recorded and not judged: it asks the twin's own calculator to reproduce the c1 "
             "table, and the package has no imaging calculator yet.")
    if QUICK:
        rec.note("Quick run: c1 was read from its committed results.json and not re-run, so the libraries it "
                 "imports are not among the input hashes of this record.")
    rec.write()
    return 0  # the record is written; `python -m nv_maser.results check S22` judges it


if __name__ == "__main__":
    sys.exit(main())
