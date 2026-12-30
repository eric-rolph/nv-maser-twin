"""plant.py - plant errors in scratch copies of the basis and record which of them c3 catches.

For every error a fresh copy is made of this folder's parent (the generator, its data, the two check results, the
frozen first issue), of the five generated files and of the files c1 read.  The error is planted by an exact
replacement of text (the run stops if the text is not found as often as stated); where the error is in a source,
the generator is run in the copy, without --accept-prose, as somebody who edits a number would run it; then c3 is
run in the copy with --planting.  "Caught" means that c3 ends with a failing check.  The tree itself is not touched.

An intended change of a typed number needs `build_basis.py --accept-prose`, which renews the record of typed numbers
(prose_numbers.json), and a wrong edit can be accepted the same way.  Every error that is planted in a source is
therefore judged a second time after that step ("caught_after_accept"): what is caught then is caught by a check
that no flag renews.  An error planted in a generated file or in a result file alone is not regenerated, so its
second verdict is its first.

M01 to M32 are the 32 errors of the document report of the second verification (its d6_generator study), planted
again in the form the re-issued sources allow: a value that was typed by hand in the first issue and is now taken
from a check is planted at the place where a hand could reach it now.  N01 to N10 are new; N08 to N10 were
chosen to find the limits of the check: an error entered twice, a wrong citation, exchanged comments.

Run:  .venv/Scripts/python.exe studies/design_basis/_chief/c3_consistency/plant.py     (about 2 minutes, 1 thread)
      ... plant.py --quick           the unplanted copy and the first six errors; writes nothing
      ... plant.py --only M07 N03    these errors; writes nothing
      ... plant.py --work DIR        make the copies in DIR instead of the system's temporary folder
      ... plant.py --keep            keep the copies
Writes planted.json next to this file (no run time in it; it holds the hash of run.py and plant.py, and c3 demands
that it is the present one).  The generator prints its table into the register: run build_basis.py afterwards.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

OUT = os.path.dirname(os.path.abspath(__file__))
CHIEF = os.path.dirname(OUT)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(CHIEF)))
CH = "studies/design_basis/_chief"
BD, RD, INP = CH + "/basis_data.py", CH + "/reissue_data.py", CH + "/inputs.py"
TPL, TPL37 = CH + "/DESIGN_BASIS.template.md", CH + "/ADR-037.template.md"
C1, C2 = CH + "/c1_baseline_head/results.json", CH + "/c2_maser_planning/results.json"
YAML, MD = "docs/design-basis/design_basis.yaml", "docs/design-basis/DESIGN_BASIS.md"
REG, ADR35, ADR37 = "docs/design-basis/research/_reissue_register.md", "docs/adr/ADR-035-design-basis-rebaseline.md", "docs/adr/ADR-037-design-basis-reissue.md"
GENERATED = (YAML, MD, REG, ADR35, ADR37)


def sub(old, new, count=1):
    """Exact replacement; the text must occur exactly `count` times."""
    def fn(s):
        if s.count(old) != count:
            raise RuntimeError(f"{s.count(old)} x {old[:70]!r}, expected {count}")
        return s.replace(old, new)
    return fn


def rx(pattern, repl, count=1, flags=re.S):
    def fn(s):
        out, n = re.subn(pattern, repl, s, flags=flags)
        if n != count:
            raise RuntimeError(f"{n} x /{pattern[:70]}/, expected {count}")
        return out
    return fn


def everywhere(pattern, repl):
    """Regex replacement of every occurrence; at least one is required."""
    def fn(s):
        out, n = re.subn(pattern, repl, s)
        if n == 0:
            raise RuntimeError(f"no /{pattern}/")
        return out
    return fn


def both(*fns):
    def fn(s):
        for f in fns:
            s = f(s)
        return s
    return fn


FACE = '"{plate_face_to_skin_m|mm|.1f}: cover {head_cover_thickness_m|mm|.2f}'
SAF001 = '"for head / trunk / limbs (L, VBB K23; at 40 C the allowed power is 0.62 W)", "S09; T-V11")'
MUTATIONS = [
    # (id, kind, what, [(file, edit)], regenerate, why it is not caught - only where none can be expected)
    ("M01", "unit slip", "plate_face_to_skin_m 0.0070 -> 7.0 (millimetres typed into a metre key)",
     [(BD, sub('("plate_face_to_skin_m", inp("FACE_TO_SKIN_M"),', '("plate_face_to_skin_m", 7.0,'))], True, ""),
    ("M02", "power of ten", "maser_field_spread_rms_max_T 1.0e-5 -> 1.0e-6",
     [(BD, sub('("maser_field_spread_rms_max_T", 1.0e-5,', '("maser_field_spread_rms_max_T", 1.0e-6,'))], True, ""),
    ("M03", "swapped depth values", "grad_x_efficiency_min_T_per_m_per_A: values of 5 mm and 10 mm exchanged",
     [(BD, sub('rule("gx_min", _times(1.0 - TOL_GRAD, _GX))', 'rule("gx_min", [_times(1.0 - TOL_GRAD, _GX)[i] for i in (1, 0, 2, 3)])'))], True, ""),
    ("M04", "swapped depth values", "plate_b0_on_axis_T: order of the four depths reversed",
     [(BD, sub('("plate_b0_on_axis_T", c1(B + "b0_mT", "mT"),', '("plate_b0_on_axis_T", list(reversed(c1(B + "b0_mT", "mT").value)),'))], True, ""),
    ("M05", "missing key", "REQ-PLT-004 names the key plate_face_to_skin_mm, which does not exist",
     [(BD, sub(FACE, FACE.replace("plate_face_to_skin_m|", "plate_face_to_skin_mm|")))], True, ""),
    ("M06", "changed count", "requirement REQ-TWN-008 deleted",
     [(BD, rx(r'R\("REQ-TWN-008".*?"S23"\)\n', ""))], True, ""),
    ("M07", "changed count", "plate_cube_count 64 -> 48 while 8 x 8 x 1 stays",
     [(BD, sub('("plate_cube_count", 64,', '("plate_cube_count", 48,'))], True, ""),
    ("M08", "wrong sign", "mag_drift_T_per_K -1.69e-4 -> +1.69e-4",
     [(BD, sub('("mag_drift_T_per_K", -1.69e-4,', '("mag_drift_T_per_K", 1.69e-4,'))], True, ""),
    ("M09", "text against key", "REQ-PLT-004 value text 7.0 -> 6.0 typed over the key, key plate_face_to_skin_m unchanged",
     [(BD, sub(FACE, FACE.replace("{plate_face_to_skin_m|mm|.1f}", "6.0")))], True, ""),
    ("M10", "wrong unit in key name", "key plate_face_to_skin_m renamed plate_face_to_skin_mm everywhere, value still 0.007",
     [(f, everywhere(r"\bplate_face_to_skin_m\b", "plate_face_to_skin_mm")) for f in (BD, TPL, TPL37)], True, ""),
    ("M11", "limit against model", "acceptance SNR at 5 mm -> 30.0 (above model x derating)",
     [(BD, sub('rule("acceptance", _times(_ACC, _SNR))', 'rule("acceptance", [30.0] + _times(_ACC, _SNR)[1:])'))], True, ""),
    ("M12", "wrong validation item", "REQ-SAF-001 (face temperature) verified by S12; T-M3 (gain-medium model; resonator cold) instead of S09; T-V11",
     [(BD, sub(SAF001, SAF001.replace("S09; T-V11", "S12; T-M3")))], True, ""),
    ("M13", "hand edit of a generated file", "design_basis.yaml only: rf_average_power_limit_W 1.0 -> 10.0",
     [(YAML, sub("rf_average_power_limit_W: 1.0  #", "rf_average_power_limit_W: 10.0  #"))], False, ""),
    ("M14", "hand edit of a generated file", "DESIGN_BASIS.md only: REQ-RFC-011 value 1.0 -> 10",
     [(MD, sub("| REQ-RFC-011 | Average RF power into coil and tank, hardware limit | 1.0, which", "| REQ-RFC-011 | Average RF power into coil and tank, hardware limit | 10, which"))], False, ""),
    ("M15", "decision record", "ADR-035: head mass 1.59 kg -> 1.45 kg",
     [(ADR35, sub("- The head weighs 1.59 kg", "- The head weighs 1.45 kg"))], False, ""),
    ("M16", "template prose", "section 1 of the template: the head mass typed as 1.45 kg in place of its token",
     [(TPL, sub("head (imaging only, {{sys_head_mass_budget_kg|kg|.2f}} kg,", "head (imaging only, 1.45 kg,"))], True, ""),
    ("M17", "number of table 8.3", "c2/results.json: design cooperativity 5.08 -> 6.08, documents regenerated (table 8.3 is no longer typed)",
     [(C2, sub('"C0": 5.075359118345813,', '"C0": 6.075359118345813,', 2))], True, ""),
    ("M18", "list length", "coil_b1_perp_per_ampere_min_T_per_A: the 20 mm value dropped (three entries)",
     [(BD, sub('rule("b1_min", _times(1.0 - TOL_B1, _B1))', 'rule("b1_min", _times(1.0 - TOL_B1, _B1)[:3])'))], True, ""),
    ("M19", "unit column", "REQ-PLT-004 unit mm -> m",
     [(BD, sub('{head_cassette_skin_m|mm|.1f}, magnet", "+-{plate_face_to_skin_tolerance_m|mm|.1f}", "mm",', '{head_cassette_skin_m|mm|.1f}, magnet", "+-{plate_face_to_skin_tolerance_m|mm|.1f}", "m",'))], True, ""),
    ("M20", "stale documents", "c1/results.json: B0 at 5 mm 68.97 -> 72.0 mT, documents not regenerated",
     [(C1, everywhere(r'"b0_mT": 68\.96928095432222,', '"b0_mT": 72.0,'))], False, ""),
    ("M21", "power of ten", "plate_dipole_moment_A_m2 151.3 -> 15.13, typed over the value of c1",
     [(BD, sub('("plate_dipole_moment_A_m2", c1(ST + "dipole_moment_Am2", "A m2"),', '("plate_dipole_moment_A_m2", 15.13,'))], True, ""),
    ("M22", "swapped pair", "maser-module distances exchanged: 2.0 m without a can, 3.2 m with a can",
     [(BD, both(sub('("sys_maser_module_distance_no_can_min_m", 3.2,', '("sys_maser_module_distance_no_can_min_m", 2.0,'),
                sub('("sys_maser_module_distance_with_can_min_m", 2.0,', '("sys_maser_module_distance_with_can_min_m", 3.2,')))], True, ""),
    ("M23", "swapped pair", "wall thicknesses exchanged: 2.9 mm at the pole ends, 5.3 mm elsewhere",
     [(BD, both(sub('("safe_wall_pole_end_min_m", 0.0053,', '("safe_wall_pole_end_min_m", 0.0029,'),
                sub('("safe_wall_other_faces_min_m", 0.0029,', '("safe_wall_other_faces_min_m", 0.0053,')))], True, ""),
    ("M24", "limit against model", "rf_tank_voltage_rating_min_V 600 -> 300 (below the model peak of 308 V)",
     [(BD, sub('("rf_tank_voltage_rating_min_V", inp("RF_TANK_VOLTAGE_RATING_V"),', '("rf_tank_voltage_rating_min_V", 300.0,'))], True, ""),
    ("M25", "power of ten", "rf_coil_peak_current_max_A 50 -> 500",
     [(BD, sub('("rf_coil_peak_current_max_A", inp("RF_COIL_CURRENT_MAX_A"),', '("rf_coil_peak_current_max_A", 500.0,'))], True, ""),
    ("M26", "unit slip", "rf_tank_c_parallel_F scaled with 1e-6 instead of 1e-9",
     [(BD, sub('("rf_tank_c_parallel_F", c1(B + "C_parallel_nF", "nF"),', '("rf_tank_c_parallel_F", [x * 1e3 for x in c1(B + "C_parallel_nF", "nF").value],'))], True, ""),
    ("M27", "unit slip", "rf_average_power_model_W scaled with 1e3 (read as kilowatts)",
     [(BD, sub('("rf_average_power_model_W", c1(B + "p_avg_W", "W"),', '("rf_average_power_model_W", c1(B + "p_avg_W", "kW"),'))], True, ""),
    ("M28", "power of ten", "const_nv_dD_dT_Hz_per_K -7.42e4 -> -7.42e1",
     [(BD, sub('("const_nv_dD_dT_Hz_per_K", -7.42e4,', '("const_nv_dD_dT_Hz_per_K", -7.42e1,'))], True, ""),
    ("M29", "swapped pair", "safe_face_temperature_max_K and safe_face_temperature_never_exceed_K exchanged (316.15 / 314.15)",
     [(BD, both(sub('("safe_face_temperature_max_K", 314.15,', '("safe_face_temperature_max_K", 316.15,'),
                sub('("safe_face_temperature_never_exceed_K", 316.15,', '("safe_face_temperature_never_exceed_K", 314.15,')))], True, ""),
    ("M30", "unit slip", "safe_face_trip_K 314.15 -> 41.0 (degrees Celsius typed into a kelvin key)",
     [(BD, sub('("safe_face_trip_K", 314.15,', '("safe_face_trip_K", 41.0,'))], True, ""),
    ("M31", "missing validation item", "REQ-SAF-001 verified by S39, which does not exist",
     [(BD, sub(SAF001, SAF001.replace("S09; T-V11", "S39; T-V11")))], True, ""),
    ("M32", "duplicate identifier", "REQ-TWN-008 renamed REQ-TWN-007 (two requirements with one identifier)",
     [(BD, sub('R("REQ-TWN-008",', 'R("REQ-TWN-007",'))], True, ""),
    ("N01", "register", "the register row VBB K21 (loose steel, label) deleted",
     [(RD, rx(r'r\("VBB K21".*?\n(?=r\("VBB K22")', ""))], True, ""),
    ("N02", "gate", "section 10.3 of the template no longer names the tether-pull requirement REQ-SAF-017",
     [(TPL, sub("(REQ-SAF-006, -007, -011, -012, -017)", "(REQ-SAF-006, -007, -011, -012)"))], True, ""),
    ("N03", "stale result", "c2/results.json carries the identifier of the first issue (a result that was not run again)",
     [(C2, sub('"basis_id": "DB-2026-12-29-R1",', '"basis_id": "DB-2026-12-29",'))], False, ""),
    ("N04", "stale input", "inputs.py: long-session RF power back to the 0.75 W of the first issue, c1 not run again, documents regenerated",
     [(INP, sub("RF_AVERAGE_POWER_LONG_SESSION_W = 0.6 ", "RF_AVERAGE_POWER_LONG_SESSION_W = 0.75 "))], True, ""),
    ("N05", "wrong key in a text", "REQ-SAF-015 prints the gradient trip time (0.5 s) where the stuck-transmitter time (0.3 s) belongs",
     [(BD, sub("within {safe_stuck_transmitter_time_max_s|s|.1f} s and after", "within {grad_trip_time_max_s|s|.1f} s and after"))], True, ""),
    ("N06", "hand edit of a generated file", "register file only: the disposition of VBS V16 changed from declined to adopted as proposed",
     [(REG, sub("| 42.4 / 19.0 / 8.29 / 3.00 | declined |", "| 42.4 / 19.0 / 8.29 / 3.00 | adopted as proposed |"))], False, ""),
    ("N07", "template prose", "ADR-037 template: 'the first issue caught 12 of 32' -> '22 of 32', record regenerated",
     [(TPL37, sub("the first issue caught 12 of 32", "the first issue caught 22 of 32"))], True, ""),
    ("N08", "error entered twice", "drop height 1.0 m -> 0.5 m in basis_data.py and in the register row VBB K10 alike",
     [(BD, sub('("safe_drop_height_m", 1.0,', '("safe_drop_height_m", 0.5,')), (RD, sub('"safe_drop_height_m": 1.0,', '"safe_drop_height_m": 0.5,'))], True,
     "the wrong value was entered in both places, and no relation of the basis ties the drop height to another value: the second entry protects against a slip, not against a decision recorded wrongly twice"),
    ("N09", "wrong citation", "basis column of REQ-SAF-003 cites VBB K21 where VBB K12 belongs",
     [(BD, sub("of housing tolerance (VBB K12);", "of housing tolerance (VBB K21);"))], True,
     "a basis column cites its evidence by name and c3 does not read the reports: a citation that points to another finding passes, and only a reader of both documents can see it"),
    ("N10", "comments", "the comments of plate_cube_count and coil_q_min exchanged in the YAML",
     [(BD, both(sub('("plate_cube_count", 64, "REQ-PLT-002"),', '("plate_cube_count", 64, "REQ-RFC-005"),'), sub('("coil_q_min", 50, "REQ-RFC-005"),', '("coil_q_min", 50, "REQ-PLT-002"),')))], True,
     "the comments of the YAML are free text: nothing compares them with the requirement that names the key"),
]


def code_hash():
    h = hashlib.sha256()
    for name in ("run.py", "plant.py"):
        with open(os.path.join(OUT, name), "rb") as f:
            h.update(f.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def copy_tree(dest):
    """The files the generator and c3 read, at their places under dest."""
    wanted = []
    for folder, dirs, files in os.walk(CHIEF):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        wanted += [os.path.relpath(os.path.join(folder, f), ROOT) for f in files if not f.endswith((".png", ".tmp", ".pyc"))]
    wanted += [g.replace("/", os.sep) for g in GENERATED]
    for results in (C1, C2):
        with open(os.path.join(ROOT, *results.split("/")), encoding="utf-8") as f:
            wanted += [rel.replace("/", os.sep) for rel in (json.load(f).get("input_files") or {})]
    wanted = list(dict.fromkeys(wanted))
    for rel in wanted:
        target = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, rel), target)


def run(tree, *script_and_args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, os.path.join(tree, *script_and_args[0].split("/"))] + list(script_and_args[1:]), capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=tree)


def judge(tree, regenerate, accept=False):
    """(caught, by, nets) of the copy in tree; accept: the generator also renews the record of typed numbers."""
    gen = run(tree, CH + "/build_basis.py", *(["--accept-prose"] if accept else [])) if regenerate else None
    results = os.path.join(tree, *CH.split("/"), "c3_consistency", "results.json")
    if os.path.exists(results):
        os.remove(results)
    c3 = run(tree, CH + "/c3_consistency/run.py", "--planting")
    failed = []
    if os.path.exists(results):
        with open(results, encoding="utf-8") as f:
            failed = [c for c in json.load(f)["checks"] if not c["ok"]]
    names = [f"{c['net']}: {c['check'][:110]}" for c in failed]
    by = "; ".join(names[:3]) + (f"; and {len(names) - 3} more" if len(names) > 3 else "")
    if c3.returncode != 0 and not names:
        by = "c3 stops: " + (c3.stderr.strip().splitlines() or ["no output"])[-1][:160]
    if gen is not None and gen.returncode != 0:
        by = "the generator refuses (" + (gen.stderr.strip().splitlines() or ["no output"])[-1][:110] + "); c3: " + by
    return c3.returncode != 0, by, sorted({c["net"] for c in failed})


def main(argv):
    only = argv[argv.index("--only") + 1:] if "--only" in argv else None
    if only:
        only = [x for x in only if not x.startswith("--")]
    todo = [m for m in MUTATIONS if (only is None or m[0] in only)]
    if "--quick" in argv:
        todo = todo[:6]
    work = os.path.abspath(argv[argv.index("--work") + 1]) if "--work" in argv else None
    if work:
        os.makedirs(work, exist_ok=True)
    work = tempfile.mkdtemp(prefix="c3_plant_", dir=work)
    try:
        base = os.path.join(work, "base")
        copy_tree(base)
        caught, by, _ = judge(shutil.copytree(base, os.path.join(work, "control")), True)
        control_passed = not caught
        print("control (nothing planted, regenerated):", "passes" if control_passed else "FAILS: " + by)
        if not control_passed:
            return 2
        records = []
        for mid, kind, what, edits, regenerate, why_not in todo:
            tree = shutil.copytree(base, os.path.join(work, mid))
            for rel, edit in edits:
                path = os.path.join(tree, *rel.split("/"))
                with open(path, encoding="utf-8") as f:
                    text = f.read()
                try:
                    new = edit(text)
                except RuntimeError as e:
                    print(f"{mid}: cannot be planted in {rel}: {e}")
                    return 2
                with open(path, "w", encoding="utf-8", newline="\n") as f:
                    f.write(new)
            caught, by, nets = judge(tree, regenerate)
            caught2, by2, nets2 = judge(tree, True, accept=True) if regenerate else (caught, by, nets)
            records.append(dict(id=mid, kind=kind, what=what, where=sorted({rel for rel, _ in edits}), regenerated=regenerate, caught=caught, by=by if caught else "",
                                nets=nets if caught else [], caught_after_accept=caught2, by_after_accept=by2 if caught2 else "", nets_after_accept=nets2 if caught2 else [],
                                why_not="" if caught and caught2 else why_not))
            print(f"{mid}  {'caught' if caught else 'NOT CAUGHT'} / {'caught' if caught2 else 'NOT CAUGHT'} after accept  {what[:60]}  <- {(by2 if caught2 else by)[:150] if caught else why_not[:150] or 'NO REASON GIVEN'}")
            if "--keep" not in argv:
                shutil.rmtree(tree, ignore_errors=True)
        n = sum(1 for r in records if r["caught"])
        n2 = sum(1 for r in records if r["caught_after_accept"])
        print(f"\n{n} of {len(records)} planted errors caught; {n2} when the record of typed numbers is renewed with the error")
        if only is None and "--quick" not in argv:
            out = dict(script=CH + "/c3_consistency/plant.py", note="each error planted in its own scratch copy; caught = c3 ends with a failing check", code_sha256=code_hash(),
                       control_passed=control_passed, planted=len(records), caught=n, caught_after_accept=n2, mutations=records)
            with open(os.path.join(OUT, "planted.json"), "w", encoding="utf-8", newline="\n") as f:
                json.dump(out, f, indent=1)
                f.write("\n")
            print("planted.json written; run build_basis.py so that the register shows this table")
        return 0
    finally:
        if "--keep" not in argv:
            shutil.rmtree(work, ignore_errors=True)
        else:
            print("copies kept in", work)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
