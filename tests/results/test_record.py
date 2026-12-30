"""nv_maser.results.Record: what a study writes."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from nv_maser import results
from nv_maser.results import record as record_module

# The fields of the records written before the schema had a version.
LEGACY_FIELDS = (
    "id", "title", "quick", "seed", "inputs", "validation", "requirements", "outputs",
    "figures", "notes", "status", "basis_sha256", "versions", "machine", "runtime_s", "command",
)
ADDED_FIELDS = (
    "schema_version", "package", "solver", "compute", "input_hashes", "bench_predictions",
    "risks", "change_requests",
)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class TestWhatIsWritten:
    def test_a_record_holds_every_old_field_and_the_new_ones(self, tree):
        data = _read(tree.passing(package="pkg-one"))
        assert set(data) == set(LEGACY_FIELDS) | set(ADDED_FIELDS)
        assert data["schema_version"] == results.SCHEMA_VERSION == 1
        assert (data["id"], data["package"], data["quick"], data["seed"]) == ("S01", "pkg-one", False, None)
        assert data["status"] == "pass"
        assert data["basis_sha256"] == results.basis_sha256(tree.root)
        assert data["machine"] == "local"
        assert data["versions"]["python"]
        assert data["runtime_s"] >= 0

    def test_the_compute_class_is_the_one_the_basis_plans(self, tree):
        assert _read(tree.passing("S01_first"))["compute"] == "local-light"
        assert _read(tree.passing("S02_second"))["compute"] == "colab"
        unknown = tree.record("S77_unplanned")
        assert _read(unknown.write())["compute"] is None

    def test_the_file_is_json_with_lf_endings_and_a_final_newline(self, tree):
        raw = tree.passing().read_bytes()
        assert b"\r" not in raw and raw.endswith(b"}\n")

    def test_the_script_is_an_input_without_being_named(self, tree):
        path = tree.passing()
        hashes = _read(path)["input_hashes"]
        script = "studies/validation/S01_first/run.py"
        assert hashes == {script: results.file_sha256(tree.root / script)}

    def test_named_input_files_are_hashed_with_lf_endings(self, tree):
        record = tree.record()
        data = tree.folder("S01_first") / "table.csv"
        data.write_bytes(b"a,b\r\n1,2\r\n")
        record.input_file(data)
        hashes = _read(record.write())["input_hashes"]
        assert list(hashes) == sorted(hashes) and len(hashes) == 2
        lf = tree.folder("S01_first") / "lf.csv"
        lf.write_bytes(b"a,b\n1,2\n")
        assert hashes["studies/validation/S01_first/table.csv"] == results.file_sha256(lf)

    def test_an_input_file_must_exist_and_lie_in_the_tree(self, tree, tmp_path):
        record = tree.record()
        with pytest.raises(results.ResultsError, match="input file not found"):
            record.input_file(tree.root / "absent.csv")
        outside = tmp_path / "outside.csv"
        outside.write_text("x\n", encoding="utf-8")
        with pytest.raises(results.ResultsError, match="outside the source tree"):
            record.input_file(outside)

    def test_numpy_values_and_non_finite_numbers_become_plain_json(self, tree):
        record = tree.record()
        record.input("grid", np.arange(3), source="made here")
        record.output("matrix", np.eye(2))
        record.output("scalar", np.float64(2.5))
        record.output("nested", {"a": (1, np.int64(2)), 3: float("inf")})
        record.output("nan", float("nan"))
        data = _read(record.write())
        assert data["inputs"]["grid"] == {"value": [0, 1, 2], "source": "made here"}
        assert data["outputs"] == {
            "matrix": [[1.0, 0.0], [0.0, 1.0]], "scalar": 2.5,
            "nested": {"a": [1, 2], "3": None}, "nan": None,
        }

    def test_solver_predictions_risks_and_change_requests(self, tree):
        record = tree.record()
        record.solver("ngspice", 42)
        record.predict("T-V1", "mass", value=0.98, unit="kg", tolerance=0.02, note="weighed with tether")
        record.risk("R3", "reduced", "dead time shorter than assumed")
        record.change_request("CR-pkg-one-01", "raise the limit")
        record.figure("a.png")
        record.note("model, nothing measured")
        data = _read(record.write())
        assert data["solver"] == {"name": "ngspice", "version": "42"}
        assert data["bench_predictions"] == [
            {"test": "T-V1", "quantity": "mass", "value": 0.98, "unit": "kg", "tolerance": 0.02,
             "note": "weighed with tether"}
        ]
        assert data["risks"] == [{"id": "R3", "status": "reduced", "note": "dead time shorter than assumed"}]
        assert data["change_requests"] == [{"id": "CR-pkg-one-01", "summary": "raise the limit"}]
        assert data["figures"] == ["a.png"] and data["notes"] == ["model, nothing measured"]

    def test_two_runs_differ_in_nothing_but_the_run_time(self, tree):
        first = _read(tree.passing())
        second = _read(tree.passing())
        first.pop("runtime_s"), second.pop("runtime_s")
        assert first == second

    def test_the_cloud_machine_is_named(self, tree, monkeypatch):
        monkeypatch.setenv("NVCLOUD", "1")
        assert _read(tree.passing())["machine"] == "colab"
        assert _read(tree.record().write(machine="workstation"))["machine"] == "workstation"


PACKAGE_STUDY = """
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from solverpkg import model
    from tests import shared_reference
    from vp import Record

    rec = Record("S01", "A study that uses a solver of the package", __file__)
    rec.version("ngspice", "42")
    rec.validate("closed form", value=model.TWO, expected=shared_reference.TWO, tolerance=1e-3)
    rec.write()
"""


class TestTheCodeAResultDependsOn:
    """A record hashed the modules it imported from studies/ only. A study that used a
    solver of the package, or a module of the tests, stayed current when that code changed."""

    def _study(self, tree):
        for folder in ("src/solverpkg", "tests"):
            (tree.root / folder).mkdir(parents=True)
            (tree.root / folder / "__init__.py").write_text("", encoding="utf-8")
        (tree.root / "src/solverpkg/model.py").write_text("TWO = 2.0\n", encoding="utf-8", newline="\n")
        (tree.root / "tests/shared_reference.py").write_text("TWO = 2.0\n", encoding="utf-8", newline="\n")
        script = tree.script("S01_first", PACKAGE_STUDY)
        done = tree.run(script)
        assert done.returncode == 0, done.stderr
        return script

    def test_imported_modules_of_the_package_and_of_the_tests_are_inputs(self, tree):
        script = self._study(tree)
        assert sorted(_read(script.parent / "results.json")["input_hashes"]) == [
            "src/solverpkg/__init__.py", "src/solverpkg/model.py",
            "studies/validation/S01_first/run.py",
            "tests/__init__.py", "tests/shared_reference.py",
        ]
        assert results.check(tree.root)[1] == []

    @pytest.mark.parametrize("changed", ["src/solverpkg/model.py", "tests/shared_reference.py"])
    def test_a_change_of_such_a_module_makes_the_record_stale(self, tree, changed):
        self._study(tree)
        (tree.root / changed).write_text("TWO = 2.0  # a faster formula\n", encoding="utf-8", newline="\n")
        (problem,) = results.check(tree.root)[1]
        assert problem.kind == "stale"
        assert problem.text == f"input {changed} changed since the run; run it again"

    def test_what_the_record_keeping_itself_loads_is_not_an_input(self):
        """Every study loads these; hashing them would make every record stale at once."""
        for path in (
            "studies/validation/vp.py", "studies/validation/collect.py", "src/nv_maser/__init__.py",
            "src/nv_maser/results/record.py", "src/nv_maser/basis/_loader.py",
        ):
            assert record_module.is_infrastructure(path), path
        for path in (
            "src/nv_maser/constants.py", "src/nv_maser/physics/__init__.py",
            "studies/validation/S01_first/helper.py", "tests/_pins.py", "src/nv_maser/results_extra.py",
        ):
            assert not record_module.is_infrastructure(path), path

    def test_versions_of_what_ran_in_another_process_can_be_named(self, tree):
        record = tree.record()
        record.version("magpylib", "5.1.1")
        record.version("ngspice", 42)
        versions = _read(record.write())["versions"]
        assert (versions["magpylib"], versions["ngspice"]) == ("5.1.1", "42")
        assert versions["python"]


class TestSolverChecks:
    def test_relative_error_against_the_expected_value(self, tree):
        record = tree.record()
        assert record.validate("a", value=1.01, expected=1.0, tolerance=0.02, reference="closed form") is True
        assert record.validate("b", value=1.03, expected=1.0, tolerance=0.02) is False
        first, second = record.data["validation"]
        assert first["error"] == pytest.approx(0.01) and first["relative"] is True
        assert first["reference"] == "closed form" and first["passed"] is True
        assert second["passed"] is False
        assert record.status() == "solver not validated"

    def test_absolute_error_on_request_and_against_zero(self, tree):
        record = tree.record()
        assert record.validate("abs", value=10.5, expected=10.0, tolerance=0.6, relative=False) is True
        assert record.validate("zero", value=1e-4, expected=0.0, tolerance=1e-3) is True
        absolute, zero = record.data["validation"]
        assert absolute["error"] == pytest.approx(0.5) and absolute["relative"] is False
        assert zero["error"] == pytest.approx(1e-4) and zero["relative"] is False

    def test_the_error_at_the_tolerance_passes(self, tree):
        record = tree.record()
        assert record.validate("edge", value=1.5, expected=1.0, tolerance=0.5) is True


class TestRequirementRows:
    @pytest.mark.parametrize(
        ("value", "limit", "comparison", "verdict"),
        [
            (0.9, 1.0, "<=", True), (1.0, 1.0, "<=", True), (1.1, 1.0, "<=", False),
            (1.1, 1.0, ">=", True), (1.0, 1.0, ">=", True), (0.9, 1.0, ">=", False),
            (0.5, (0.4, 0.6), "within", True), (0.4, (0.4, 0.6), "within", True),
            (0.7, (0.4, 0.6), "within", False),
            (0.7, None, "info", None), (0.7, 1.0, "info", None), (0.7, None, "<=", None),
            (float("nan"), 1.0, "<=", False),
        ],
    )
    def test_verdicts(self, tree, value, limit, comparison, verdict):
        record = tree.record()
        assert record.require("REQ-AAA-001", "q", value=value, unit="kg", limit=limit, comparison=comparison) is verdict
        (row,) = record.data["requirements"]
        assert row["passed"] is verdict and row["comparison"] == comparison
        assert row["limit"] == (list(limit) if isinstance(limit, tuple) else limit)
        if math.isnan(value):
            assert row["value"] is None
            assert results.judge(row["value"], row["limit"], comparison) is False

    def test_an_unknown_comparison_is_refused(self, tree):
        with pytest.raises(ValueError, match="comparison must be one of"):
            tree.record().require("REQ-AAA-001", "q", value=1, unit="kg", limit=1, comparison="<")

    def test_the_key_of_the_limit_is_recorded_when_given(self, tree):
        record = tree.record()
        limit = results.basis(tree.root)["plate_mass_max_kg"]
        record.require("REQ-AAA-001", "mass", value=0.98, unit="kg", limit=limit, comparison="<=",
                       key="plate_mass_max_kg", note="first build")
        record.require("REQ-AAA-002", "field", value=0.07, unit="T")
        with_key, without = record.data["requirements"]
        assert with_key["limit_key"] == "plate_mass_max_kg" and with_key["note"] == "first build"
        assert "limit_key" not in without

    def test_status_follows_the_rows(self, tree):
        record = tree.record()
        assert record.status() == "pass"
        record.require("REQ-AAA-002", "info only", value=1, unit="T")
        assert record.status() == "pass"
        record.require("REQ-AAA-001", "too heavy", value=1.2, unit="kg", limit=1.0, comparison="<=")
        assert record.status() == "requirement not met"
        record.validate("bad solver", value=2.0, expected=1.0, tolerance=0.1)
        assert record.status() == "solver not validated"


class TestTheSourceTree:
    def test_the_root_is_found_from_a_study_folder(self, tree):
        assert results.repo_root(tree.folder("S01_first")) == tree.root
        assert results.Record("S01", "t", tree.folder("S01_first") / "run.py").root == tree.root

    def test_the_root_of_this_repository_is_found_from_the_package(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)  # not in any source tree: the package's own tree is used
        root = results.repo_root()
        assert (root / results.BASIS_RELATIVE_PATH).is_file()
        assert (root / "src" / "nv_maser" / "results").is_dir()

    def test_a_folder_outside_any_tree_is_an_error(self, tmp_path):
        with pytest.raises(results.ResultsError, match="no source tree found"):
            results.repo_root(tmp_path)

    def test_the_basis_is_the_plain_dictionary_of_that_tree(self, tree):
        data = results.basis(tree.root)
        assert data["plate_depth_m"] == [0.005, 0.01]
        assert set(data["requirements"]) == {"REQ-AAA-001", "REQ-AAA-002", "REQ-BBB-001"}
        tree.basis_file.write_text("- 1\n", encoding="utf-8")
        with pytest.raises(results.ResultsError, match="not a mapping"):
            results.basis(tree.root)

    def test_the_basis_hash_ignores_the_line_endings_of_the_checkout(self, tree):
        from tests.results.conftest import BASIS

        lf = results.basis_sha256(tree.root)
        tree.write_basis(BASIS, newline="\r\n")
        assert b"\r\n" in tree.basis_file.read_bytes()
        assert results.basis_sha256(tree.root) == lf

    def test_a_study_can_be_run_against_another_issue(self, tree, monkeypatch):
        in_force = results.basis_sha256(tree.root)
        earlier = tree.root / "earlier" / "design_basis.yaml"
        earlier.parent.mkdir()
        earlier.write_text(tree.basis_file.read_text(encoding="utf-8").replace("TEST-BASIS-1", "TEST-BASIS-0"),
                           encoding="utf-8", newline="\n")
        monkeypatch.setenv(record_module.STUDY_BASIS_VARIABLE, "earlier/design_basis.yaml")
        assert results.basis(tree.root)["basis_id"] == "TEST-BASIS-0"
        assert results.basis_sha256(tree.root) != in_force
        monkeypatch.setenv(record_module.STUDY_BASIS_VARIABLE, str(earlier))
        assert results.basis(tree.root)["basis_id"] == "TEST-BASIS-0"
        monkeypatch.setenv(record_module.STUDY_BASIS_VARIABLE, " ")
        assert results.basis_sha256(tree.root) == in_force

    def test_another_issue_that_does_not_exist_is_an_error(self, tree, monkeypatch):
        monkeypatch.setenv(record_module.STUDY_BASIS_VARIABLE, "earlier/missing.yaml")
        with pytest.raises(results.ResultsError, match="names no file: earlier/missing.yaml"):
            results.basis(tree.root)

    def test_a_study_started_by_another_program_still_gets_a_command(self, tree, monkeypatch):
        monkeypatch.setattr(record_module.sys, "argv", ["somewhere/else/pytest", "-q"])
        data = _read(tree.passing())
        assert data["command"] == "python studies/validation/S01_first/run.py"
