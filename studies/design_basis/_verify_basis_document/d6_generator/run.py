"""d6 - verifier D: the generator of the design basis and the consistency check c3.

A  Regeneration.  The generator (build_basis.py with basis_data.py, the template and c1/results.json) is copied
   unchanged into a scratch tree and run there; both outputs are compared byte for byte with the committed files.
B  Baseline.  c3 is run unchanged on the scratch tree (it must pass there as it does in the repository).
C  Mutations.  One defect at a time is planted in a scratch copy (in basis_data.py, in the template, in the decision
   record, in c1/results.json or in a generated file), the files are regenerated where the defect is in a source, and
   c3 is run.  A defect is "caught" if the generator stops or c3 exits non-zero.
D  Reach of c3.  Which parameter keys can change the outcome of any c3 check at all (keys that c3 reads by name).
E  Line endings.  The generator writes LF; the scratch tree shows what a checkout with CRLF conversion does to c3.

Nothing in the repository is written except results.json next to this file.  The scratch tree is created under
--scratch (default: a folder in the system temporary directory) and is deleted at the end unless --keep is given.

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_document/d6_generator/run.py   (about 1 min, 1 thread)
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import vdoc  # noqa: E402

ROOT = vdoc.ROOT
CHIEF_REL = "studies/design_basis/_chief"
FILES = [  # everything the generator and c3 read
    CHIEF_REL + "/basis_data.py", CHIEF_REL + "/build_basis.py", CHIEF_REL + "/DESIGN_BASIS.template.md",
    CHIEF_REL + "/c1_baseline_head/results.json", CHIEF_REL + "/c2_maser_planning/results.json",
    CHIEF_REL + "/c3_consistency/run.py", "docs/adr/ADR-035-design-basis-rebaseline.md",
]
GENERATED = ["docs/design-basis/DESIGN_BASIS.md", "docs/design-basis/design_basis.yaml"]
BD, TPL, ADR = CHIEF_REL + "/basis_data.py", CHIEF_REL + "/DESIGN_BASIS.template.md", "docs/adr/ADR-035-design-basis-rebaseline.md"
C1 = CHIEF_REL + "/c1_baseline_head/results.json"
MD, YM = GENERATED


def sha(path):
    return hashlib.sha256(vdoc.read_bytes(path)).hexdigest()


def make_tree(dst):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    for f in FILES:
        os.makedirs(os.path.dirname(os.path.join(dst, f)), exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, f), os.path.join(dst, f))
    os.makedirs(os.path.join(dst, "docs", "design-basis"), exist_ok=True)


def run(tree, script):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
    p = subprocess.run([sys.executable, os.path.join(tree, script)], cwd=tree, capture_output=True, text=True, env=env)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def edit(tree, relpath, old, new, count=1, regex=False):
    """Exact replacement; stops if the text to replace does not occur exactly `count` times."""
    path = os.path.join(tree, relpath)
    with open(path, encoding="utf-8", newline="") as f:
        s = f.read()
    n = len(re.findall(old, s, flags=re.M)) if regex else s.count(old)
    if n != count:
        raise RuntimeError("mutation text occurs %d times, expected %d: %r in %s" % (n, count, old[:60], relpath))
    s = re.sub(old, new, s, flags=re.M) if regex else s.replace(old, new)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(s)


def c3_failures(tree):
    p = os.path.join(tree, CHIEF_REL, "c3_consistency", "results.json")
    if not os.path.exists(p):
        return None
    return [c["check"] for c in json.load(open(p))["checks"] if not c["ok"]]


# --------------------------------------------------------------------------------------------- mutations
# (id, class, what was planted, where, list of edits, regenerate after the edit?)
# an edit is (file, old, new) or (file, old, new, count) or (file, old, new, count, "regex")
M = []


def mut(mid, cls, what, edits, regenerate=True):
    M.append(dict(id=mid, cls=cls, what=what, edits=edits, regenerate=regenerate))


mut("M01", "unit slip", "plate_face_to_skin_m 0.0070 -> 7.0 (millimetres typed into a metre key)",
    [(BD, '("plate_face_to_skin_m", 0.0070,', '("plate_face_to_skin_m", 7.0,')])
mut("M02", "power of ten", "maser_field_spread_rms_max_T 1.0e-5 -> 1.0e-6",
    [(BD, '("maser_field_spread_rms_max_T", 1.0e-5,', '("maser_field_spread_rms_max_T", 1.0e-6,')])
mut("M03", "swapped depth values", "grad_x_efficiency_min_T_per_m_per_A: values of 5 mm and 10 mm exchanged (hand-typed list)",
    [(BD, "[9.2e-3, 5.2e-3, 2.6e-3, 1.2e-3]", "[5.2e-3, 9.2e-3, 2.6e-3, 1.2e-3]")])
mut("M04", "swapped depth values", "plate_b0_on_axis_T: order of the four depths reversed (list taken from c1)",
    [(BD, '("plate_b0_on_axis_T", _col("b0_mT", 1e-3),', '("plate_b0_on_axis_T", _col("b0_mT", 1e-3)[::-1],')])
mut("M05", "missing key", "REQ-PLT-004 names the key plate_face_to_skin_mm, which does not exist",
    [(BD, '"S22; T-V2", ["plate_face_to_skin_m"])', '"S22; T-V2", ["plate_face_to_skin_mm"])')])
mut("M06", "changed count", "requirement REQ-TWN-008 deleted (166 requirements; the decision record says 167)",
    [(BD, r'^R\("REQ-TWN-008".*\n', "", 1, "regex")])
mut("M07", "changed count", "plate_cube_count 64 -> 48 while 8 x 8 x 1 stays",
    [(BD, '("plate_cube_count", 64,', '("plate_cube_count", 48,')])
mut("M08", "wrong sign", "mag_drift_T_per_K -1.69e-4 -> +1.69e-4",
    [(BD, '("mag_drift_T_per_K", -1.69e-4,', '("mag_drift_T_per_K", 1.69e-4,')])
mut("M09", "text against key", "REQ-PLT-004 value text 7.0 -> 6.0, key plate_face_to_skin_m unchanged",
    [(BD, '"7.0 (cover 0.7, wire centre 1.2, shield 5.7, gradient board, magnet)"', '"6.0 (cover 0.7, wire centre 1.2, shield 5.7, gradient board, magnet)"')])
mut("M10", "wrong unit in key name", "key plate_face_to_skin_m renamed plate_face_to_skin_mm everywhere, value still 0.007",
    [(BD, '"plate_face_to_skin_m"', '"plate_face_to_skin_mm"', 2)])
mut("M11", "limit against model", "acceptance SNR at 5 mm 28.0 -> 30.0 (above model x derating)",
    [(BD, "ACC = [28.0, 12.0, 5.4, 2.1]", "ACC = [30.0, 12.0, 5.4, 2.1]")])
mut("M12", "wrong validation item", "REQ-SAF-001 (face temperature) verified by S12; T-M3 (gain-medium model; resonator cold) instead of S09; T-V11",
    [(BD, '"SYS-03 (L: IEC 60601-1:2005 11.1.2.2, excerpt)", "S09; T-V11",', '"SYS-03 (L: IEC 60601-1:2005 11.1.2.2, excerpt)", "S12; T-M3",')])
mut("M13", "hand edit of a generated file", "design_basis.yaml only: rf_average_power_limit_W 1.0 -> 10.0",
    [(YM, "rf_average_power_limit_W: 1.0  #", "rf_average_power_limit_W: 10.0  #")], regenerate=False)
mut("M14", "hand edit of a generated file", "DESIGN_BASIS.md only: REQ-RFC-011 value 1.0 -> 10",
    [(MD, "| 1.0; 0.75 with a cast former if a session may exceed 60 min |", "| 10; 0.75 with a cast former if a session may exceed 60 min |")], regenerate=False)
mut("M15", "decision record", "ADR-035: head mass 1.54 kg -> 1.45 kg",
    [(ADR, "The head weighs 1.54 kg", "The head weighs 1.45 kg")], regenerate=False)
mut("M16", "template prose", "section 1 of the template: head 1.54 kg -> 1.45 kg",
    [(TPL, "head (imaging only, 1.54 kg, 1.8 W)", "head (imaging only, 1.45 kg, 1.8 W)")])
mut("M17", "template prose", "table 8.3 of the template: design cooperativity 5.1 -> 6.1",
    [(TPL, "| **5.1** | **72** |", "| **6.1** | **72** |")])
mut("M18", "list length", "coil_b1_perp_per_ampere_min_T_per_A: the 20 mm value dropped (three entries)",
    [(BD, "[1.08e-4, 6.2e-5, 3.4e-5, 1.9e-5]", "[1.08e-4, 6.2e-5, 3.4e-5]")])
mut("M19", "unit column", "REQ-PLT-004 unit mm -> m",
    [(BD, 'gradient board, magnet)", "+-0.2", "mm",', 'gradient board, magnet)", "+-0.2", "m",')])
mut("M20", "stale documents", "c1/results.json: B0 at 5 mm 68.97 -> 72.0 mT, documents not regenerated",
    [(C1, r'"b0_mT": 68\.969280954322\d*', '"b0_mT": 72.0', 2, "regex")], regenerate=False)
mut("M21", "power of ten", "plate_dipole_moment_A_m2 151.3 -> 15.13 (a hand-typed value that c3 compares with c1)",
    [(BD, '("plate_dipole_moment_A_m2", 151.3,', '("plate_dipole_moment_A_m2", 15.13,')])
mut("M22", "swapped pair", "maser-module distances exchanged: 2.0 m without a can, 3.2 m with a can",
    [(BD, '("sys_maser_module_distance_no_can_min_m", 3.2,', '("sys_maser_module_distance_no_can_min_m", 2.0,'),
     (BD, '("sys_maser_module_distance_with_can_min_m", 2.0,', '("sys_maser_module_distance_with_can_min_m", 3.2,')])
mut("M23", "swapped pair", "wall thicknesses exchanged: 2.6 mm at the pole ends, 5.0 mm elsewhere",
    [(BD, '("safe_wall_pole_end_min_m", 0.0050,', '("safe_wall_pole_end_min_m", 0.0026,'),
     (BD, '("safe_wall_other_faces_min_m", 0.0026,', '("safe_wall_other_faces_min_m", 0.0050,')])
mut("M24", "limit against model", "rf_tank_voltage_rating_min_V 600 -> 300 (below the model peak of 328 V)",
    [(BD, '("rf_tank_voltage_rating_min_V", 600.0,', '("rf_tank_voltage_rating_min_V", 300.0,')])
mut("M25", "power of ten", "rf_coil_peak_current_max_A 50 -> 500",
    [(BD, '("rf_coil_peak_current_max_A", 50.0,', '("rf_coil_peak_current_max_A", 500.0,')])
mut("M26", "unit slip", "rf_tank_c_parallel_F scaled with 1e-6 instead of 1e-9 (list taken from c1, compared by c3)",
    [(BD, '("rf_tank_c_parallel_F", _col("C_parallel_nF", 1e-9),', '("rf_tank_c_parallel_F", _col("C_parallel_nF", 1e-6),')])
mut("M27", "unit slip", "rf_average_power_model_W scaled with 1e3 (list taken from c1, not compared by c3)",
    [(BD, '("rf_average_power_model_W", _col("p_avg_W", 1.0, 2),', '("rf_average_power_model_W", _col("p_avg_W", 1e3, 2),')])
mut("M28", "power of ten", "const_nv_dD_dT_Hz_per_K -7.42e4 -> -7.42e1",
    [(BD, '("const_nv_dD_dT_Hz_per_K", -7.42e4,', '("const_nv_dD_dT_Hz_per_K", -7.42e1,')])
mut("M29", "swapped pair", "safe_face_temperature_max_K and safe_face_temperature_never_exceed_K exchanged (316.15 / 314.15)",
    [(BD, '("safe_face_temperature_max_K", 314.15,', '("safe_face_temperature_max_K", 316.15,'),
     (BD, '("safe_face_temperature_never_exceed_K", 316.15,', '("safe_face_temperature_never_exceed_K", 314.15,')])
mut("M30", "unit slip", "safe_face_trip_K 314.15 -> 41.0 (degrees Celsius typed into a kelvin key)",
    [(BD, '("safe_face_trip_K", 314.15,', '("safe_face_trip_K", 41.0,')])
mut("M31", "missing validation item", "REQ-SAF-001 verified by S27, which does not exist",
    [(BD, '"SYS-03 (L: IEC 60601-1:2005 11.1.2.2, excerpt)", "S09; T-V11",', '"SYS-03 (L: IEC 60601-1:2005 11.1.2.2, excerpt)", "S27; T-V11",')])
mut("M32", "duplicate identifier", "REQ-TWN-008 renamed REQ-TWN-007 (two requirements with one identifier)",
    [(BD, 'R("REQ-TWN-008",', 'R("REQ-TWN-007",')])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=os.path.join(tempfile.gettempdir(), "verify_basis_document_d6"))
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.scratch, exist_ok=True)
    res = {"script": "studies/design_basis/_verify_basis_document/d6_generator/run.py"}

    # ---------------------------------------------------------------- A regeneration
    base = os.path.join(a.scratch, "baseline")
    make_tree(base)
    rc, out = run(base, CHIEF_REL + "/build_basis.py")
    A = {"generator_exit_code": rc, "generator_message": out.strip().splitlines()[-1] if out.strip() else "", "files": {}}
    for g in GENERATED:
        committed, regenerated = os.path.join(ROOT, g), os.path.join(base, g)
        A["files"][g] = dict(sha256_committed=sha(committed), sha256_regenerated=sha(regenerated),
                             bytes_committed=os.path.getsize(committed), bytes_regenerated=os.path.getsize(regenerated),
                             identical=vdoc.read_bytes(committed) == vdoc.read_bytes(regenerated),
                             committed_has_crlf=b"\r\n" in vdoc.read_bytes(committed))
    A["byte_for_byte"] = all(f["identical"] for f in A["files"].values())
    # second run in the same tree: is the generator idempotent?
    first = {g: sha(os.path.join(base, g)) for g in GENERATED}
    run(base, CHIEF_REL + "/build_basis.py")
    A["second_run_identical"] = all(first[g] == sha(os.path.join(base, g)) for g in GENERATED)
    res["A_regeneration"] = A
    print("A regenerated byte for byte:", A["byte_for_byte"], "| idempotent:", A["second_run_identical"])

    # ---------------------------------------------------------------- B baseline of c3
    rc, out = run(base, CHIEF_REL + "/c3_consistency/run.py")
    b3 = json.load(open(os.path.join(base, CHIEF_REL, "c3_consistency", "results.json")))
    committed_c3 = json.load(open(os.path.join(ROOT, CHIEF_REL, "c3_consistency", "results.json")))
    res["B_c3_baseline"] = dict(exit_code=rc, checks=len(b3["checks"]), all_passed=b3["all_passed"],
                                same_check_list_as_committed_results=[c["check"] for c in b3["checks"]] == [c["check"] for c in committed_c3["checks"]],
                                committed_results_all_passed=committed_c3["all_passed"],
                                requirements_without_a_simulation=b3["requirements_without_a_simulation"],
                                requirements_without_a_bench_test=b3["requirements_without_a_bench_test"])
    print("B c3 on the scratch copy: exit", rc, "checks", len(b3["checks"]))

    # ---------------------------------------------------------------- C mutations
    rows = []
    for m in M:
        tree = os.path.join(a.scratch, m["id"])
        make_tree(tree)
        # start from freshly generated documents, as in the repository
        for g in GENERATED:
            shutil.copyfile(os.path.join(base, g), os.path.join(tree, g))
        for e in m["edits"]:
            edit(tree, e[0], e[1], e[2], e[3] if len(e) > 3 else 1, regex=len(e) > 4)
        gen_rc, gen_msg = None, ""
        if m["regenerate"]:
            gen_rc, gen_out = run(tree, CHIEF_REL + "/build_basis.py")
            gen_msg = gen_out.strip().splitlines()[-1][:160] if gen_out.strip() else ""
        if gen_rc not in (None, 0):
            row = dict(id=m["id"], cls=m["cls"], planted=m["what"], regenerated=True, generator_stopped=True,
                       generator_message=gen_msg, c3_exit_code=None, c3_failed_checks=[], caught=True, caught_by="generator")
        else:
            c3_rc, _ = run(tree, CHIEF_REL + "/c3_consistency/run.py")
            fails = c3_failures(tree)
            if fails is None:
                fails = ["c3 stopped with an exception before writing its results"]
            row = dict(id=m["id"], cls=m["cls"], planted=m["what"], regenerated=m["regenerate"], generator_stopped=False,
                       generator_message="", c3_exit_code=c3_rc, c3_failed_checks=fails, caught=c3_rc != 0,
                       caught_by="c3" if c3_rc != 0 else "nothing")
        rows.append(row)
        print("%s %-28s %-8s %s" % (row["id"], row["cls"], "CAUGHT" if row["caught"] else "missed", row["planted"][:78]))
    res["C_mutations"] = rows
    res["C_summary"] = dict(planted=len(rows), caught=sum(r["caught"] for r in rows), missed=sum(not r["caught"] for r in rows),
                            missed_ids=[r["id"] for r in rows if not r["caught"]],
                            caught_by_generator=[r["id"] for r in rows if r["caught_by"] == "generator"])

    # ---------------------------------------------------------------- D reach of c3
    src = vdoc.read(os.path.join(ROOT, CHIEF_REL, "c3_consistency", "run.py"))
    basis = vdoc.load_basis()
    read_by_name = sorted(k for k in basis["order"] if re.search(r'"%s"' % re.escape(k), src))
    in_req = sorted({k for r in basis["requirements"].values() for k in r["keys"]})
    res["D_reach_of_c3"] = dict(
        parameters=len(basis["order"]), parameters_whose_value_c3_reads=len(read_by_name), keys_read=read_by_name,
        parameters_named_by_a_requirement=len(in_req),
        parameters_named_by_no_requirement=sorted(set(basis["order"]) - set(in_req)),
        requirements_without_keys=sorted(i for i, r in basis["requirements"].items() if not r["keys"]),
        note="a value that c3 does not read by name can be wrong in any way without a failing check; requirement texts, units, "
             "tolerances and bases are compared with nothing; the Markdown tables are compared with the YAML by identifier only")
    print("D c3 reads the value of %d of %d parameters" % (len(read_by_name), len(basis["order"])))

    # ---------------------------------------------------------------- E line endings
    tree = os.path.join(a.scratch, "crlf")
    make_tree(tree)
    for g in GENERATED:
        data = vdoc.read_bytes(os.path.join(base, g)).replace(b"\n", b"\r\n")
        with open(os.path.join(tree, g), "wb") as f:
            f.write(data)
    rc, _ = run(tree, CHIEF_REL + "/c3_consistency/run.py")
    ga = os.path.join(ROOT, ".gitattributes")
    rule = [ln.strip() for ln in vdoc.read(ga).split("\n") if "eol=lf" in ln and not ln.lstrip().startswith("#")] if os.path.exists(ga) else []
    res["E_line_endings"] = dict(
        c3_exit_code_with_crlf_checkout=rc, c3_failed_checks=c3_failures(tree),
        sha256_yaml_lf=sha(os.path.join(base, YM)), sha256_yaml_crlf=sha(os.path.join(tree, YM)),
        gitattributes_in_repository=os.path.exists(ga), gitattributes_eol_lf_rules=rule,
        note="without an eol rule a checkout under core.autocrlf=true stores CRLF; the hash of the file then differs from the vendored one")
    res["audited_files_sha256"] = {f: sha(os.path.join(ROOT, f)) for f in GENERATED + [ADR, BD, TPL, CHIEF_REL + "/build_basis.py",
                                                                                    CHIEF_REL + "/c3_consistency/run.py", C1,
                                                                                    CHIEF_REL + "/c2_maser_planning/results.json"]}
    print("E c3 on a CRLF checkout: exit", rc, res["E_line_endings"]["c3_failed_checks"])

    vdoc.dump_json(os.path.join(HERE, "results.json"), res)
    if not a.keep:
        shutil.rmtree(a.scratch, ignore_errors=True)
    print("caught %d of %d; missed: %s" % (res["C_summary"]["caught"], len(rows), ", ".join(res["C_summary"]["missed_ids"])))


if __name__ == "__main__":
    main()
