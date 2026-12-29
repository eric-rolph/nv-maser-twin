"""The checker: a record counts only when it is current, sound and consistent."""
from __future__ import annotations

import copy
import json
import shutil

import pytest

from nv_maser import results
from nv_maser.results import checker

from .conftest import BASIS, DATA


def _kinds(problems):
    return sorted({problem.kind for problem in problems})


def _edit(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")


def _one(tree, item="S01"):
    studies, problems = results.check(tree.root, {item})
    (study,) = studies
    return study, problems


class TestASoundRecord:
    def test_it_has_no_problem_and_counts(self, tree):
        tree.passing()
        study, problems = _one(tree)
        assert problems == [] and study.problems == []
        assert study.counts and study.verdict == "pass"
        assert study.item == "S01" and study.path == "studies/validation/S01_first/results.json"

    def test_a_record_that_judges_nothing_does_not_read_as_a_pass(self, tree):
        """A status report with rows that only inform showed up as "pass"."""
        record = tree.record()
        record.validate("closed form", value=1.0, expected=1.0, tolerance=1e-3)
        record.require("REQ-AAA-001", "pins that name it", value=2, unit="count")
        record.write()
        study, problems = _one(tree)
        assert problems == [] and study.counts
        assert study.verdict == "recorded, nothing judged"
        assert results.build(tree.root)["summary"]["simulations_passing"] == 0
        # A record without any requirement row has judged nothing either.
        tree.record("S02_second").write()
        assert _one(tree, "S02")[0].verdict == "recorded, nothing judged"

    def test_every_record_is_read_when_no_item_is_named(self, tree):
        tree.passing("S01_first")
        tree.passing("S02_second")
        studies, problems = results.check(tree.root)
        assert [study.item for study in studies] == ["S01", "S02"] and problems == []
        assert results.record_paths(tree.root) == [
            tree.studies / "S01_first" / "results.json",
            tree.studies / "S02_second" / "results.json",
        ]


class TestStaleness:
    def test_a_changed_design_basis_makes_the_record_stale(self, tree):
        tree.passing()
        changed = copy.deepcopy(BASIS)
        changed["plate_mass_max_kg"] = 1.1
        tree.write_basis(changed)
        study, problems = _one(tree)
        assert _kinds(problems) == [checker.STALE_BASIS]
        assert "another version of design_basis.yaml" in str(problems[0])
        assert not study.counts and study.verdict == "stale"
        assert checker.STALE_BASIS in checker.BLOCKING and checker.STALE_BASIS != checker.STALE

    def test_only_the_line_endings_of_the_basis_changed_is_not_stale(self, tree):
        tree.passing()
        tree.write_basis(BASIS, newline="\r\n")
        assert _one(tree)[1] == []

    def test_a_hash_taken_from_crlf_bytes_is_the_same_basis(self, tree):
        """The first helper hashed the bytes of the checkout, CRLF included."""
        import hashlib

        path = tree.passing()
        crlf = tree.basis_file.read_bytes().replace(b"\n", b"\r\n")
        _edit(path, lambda data: data.update(basis_sha256=hashlib.sha256(crlf).hexdigest()))
        assert _one(tree)[1] == []

    def test_a_changed_input_makes_the_record_stale(self, tree):
        record = tree.record()
        table = tree.folder("S01_first") / "table.csv"
        table.write_text("a,b\n1,2\n", encoding="utf-8", newline="\n")
        record.input_file(table)
        record.write()
        assert _one(tree)[1] == []
        table.write_text("a,b\n1,3\n", encoding="utf-8", newline="\n")
        study, problems = _one(tree)
        assert _kinds(problems) == [checker.STALE] and not study.counts
        assert str(problems[0]).endswith(
            "input studies/validation/S01_first/table.csv changed since the run; run it again"
        )

    def test_a_changed_script_makes_the_record_stale(self, tree):
        tree.passing()
        (tree.folder("S01_first") / "run.py").write_text("# another model\n", encoding="utf-8")
        (problem,) = _one(tree)[1]
        assert problem.kind == checker.STALE and "run.py changed since the run" in problem.text

    def test_a_removed_input_makes_the_record_stale(self, tree):
        record = tree.record()
        table = tree.folder("S01_first") / "table.csv"
        table.write_text("a\n", encoding="utf-8")
        record.input_file(table)
        record.write()
        table.unlink()
        (problem,) = _one(tree)[1]
        assert problem.kind == checker.STALE and "no longer exists" in problem.text

    def test_line_endings_of_an_input_do_not_matter(self, tree):
        record = tree.record()
        table = tree.folder("S01_first") / "table.csv"
        table.write_bytes(b"a,b\n1,2\n")
        record.input_file(table)
        record.write()
        table.write_bytes(b"a,b\r\n1,2\r\n")
        assert _one(tree)[1] == []


class TestRowsThatFail:
    def test_a_requirement_that_is_not_met_is_a_problem(self, tree):
        record = tree.record()
        record.require("REQ-AAA-001", "mass", value=1.2, unit="kg", limit=1.0, comparison="<=")
        record.write()
        study, (problem,) = _one(tree)
        assert problem.kind == checker.NOT_MET
        assert problem.text == "REQ-AAA-001 not met: mass = 1.2 kg (limit <= 1.0)"
        assert study.counts, "the row stands as a result: the requirement is not met"
        assert study.verdict == "requirement not met"

    def test_a_waiver_with_a_reason_lets_the_gate_pass_and_stays_visible(self, tree):
        record = tree.record()
        record.require("REQ-AAA-001", "mass", value=1.2, unit="kg", limit=1.0, comparison="<=")
        record.write()
        waivers = tree.folder("S01_first") / "waivers.json"
        waivers.write_text(json.dumps({"REQ-AAA-001": "CR-pkg-one-01 asks for 1.25 kg"}), encoding="utf-8")
        study, problems = _one(tree)
        assert problems == []
        assert study.waivers == {"REQ-AAA-001": "CR-pkg-one-01 asks for 1.25 kg"}
        assert study.verdict == "pass with waivers"

    @pytest.mark.parametrize("text", ["not json", "[1]", '{"REQ-AAA-001": ""}', '{"REQ-AAA-001": 3}'])
    def test_a_waiver_file_without_reasons_waives_nothing(self, tree, text):
        record = tree.record()
        record.require("REQ-AAA-001", "mass", value=1.2, unit="kg", limit=1.0, comparison="<=")
        record.write()
        (tree.folder("S01_first") / "waivers.json").write_text(text, encoding="utf-8")
        _, problems = _one(tree)
        assert _kinds(problems) == sorted([checker.MALFORMED, checker.NOT_MET])

    def test_a_failed_solver_check_disqualifies_the_record(self, tree):
        record = tree.record()
        record.validate("closed form", value=1.5, expected=1.0, tolerance=0.01)
        record.require("REQ-AAA-001", "mass", value=0.9, unit="kg", limit=1.0, comparison="<=")
        record.write()
        study, (problem,) = _one(tree)
        assert problem.kind == checker.SOLVER
        assert problem.text == "solver check failed: closed form (error 0.5, tolerance 0.01)"
        assert not study.counts and study.verdict == "solver not validated"

    def test_a_quick_run_does_not_count(self, tree):
        tree.passing(quick=True)
        study, (problem,) = _one(tree)
        assert problem.kind == checker.QUICK and problem.text == "only a quick run is recorded"
        assert not study.counts and study.verdict == "quick run only"


class TestVerdictsMustFollowFromTheNumbers:
    """A record is a file; its verdicts are recomputed, not believed."""

    def test_a_failing_row_edited_to_pass_is_caught(self, tree):
        record = tree.record()
        record.require("REQ-AAA-001", "mass", value=1.2, unit="kg", limit=1.0, comparison="<=")
        path = record.write()

        def polish(data):
            data["requirements"][0]["passed"] = True
            data["status"] = "pass"

        _edit(path, polish)
        study, (problem,) = _one(tree)
        assert problem.kind == checker.INCONSISTENT and not study.counts
        assert "recorded as passed = True, but 1.2 <= 1.0 gives False" in problem.text

    def test_a_solver_check_edited_to_pass_is_caught(self, tree):
        record = tree.record()
        record.validate("closed form", value=1.5, expected=1.0, tolerance=0.01)
        path = record.write()

        def polish(data):
            data["validation"][0]["passed"] = True
            data["status"] = "pass"

        _edit(path, polish)
        (problem,) = _one(tree)[1]
        assert problem.kind == checker.INCONSISTENT
        assert "recorded as passed, but its error is 0.5 against a tolerance of 0.01" in problem.text

    def test_a_status_that_contradicts_the_rows_is_caught(self, tree):
        path = tree.passing()
        _edit(path, lambda data: data.update(status="requirement not met"))
        (problem,) = _one(tree)[1]
        assert problem.kind == checker.INCONSISTENT
        assert problem.text == "status is 'requirement not met', the rows give 'pass'"

    def test_rows_that_cannot_be_recomputed_are_reported(self, tree):
        path = tree.passing()

        def spoil(data):
            data["validation"][0]["value"] = None
            data["requirements"][0]["comparison"] = "<"
            data["requirements"].append(dict(data["requirements"][0], comparison="within", limit=3.0))

        _edit(path, spoil)
        texts = [problem.text for problem in _one(tree)[1] if problem.kind == checker.INCONSISTENT]
        assert "solver check 'closed form' passed without numbers" in texts
        assert "REQ-BBB-001: unknown comparison '<'" not in texts  # the row is REQ-AAA-001 in S01
        assert "REQ-AAA-001: unknown comparison '<'" in texts
        assert "REQ-AAA-001: value 0.9 cannot be compared with 3.0" in texts


class TestALimitIsTheValueOfTheKeyItNames:
    """A row said its limit was plate_mass_max_kg and carried the value of another key."""

    def _record(self, tree, **row):
        record = tree.record()
        arguments = dict(value=0.9, unit="kg", limit=1.0, comparison="<=", key="plate_mass_max_kg")
        arguments.update(row)
        record.require("REQ-AAA-001", "the quantity", **arguments)
        record.write()
        return _one(tree)

    def test_the_value_of_the_key_is_accepted(self, tree):
        assert self._record(tree)[1] == []
        assert self._record(tree, limit=1, comparison=">=", value=2)[1] == []

    def test_another_number_under_the_name_of_the_key_is_caught(self, tree):
        study, (problem,) = self._record(tree, limit=1.5)
        assert problem.kind == checker.INCONSISTENT and not study.counts
        assert problem.text == (
            "REQ-AAA-001: the limit 1.5 is said to be plate_mass_max_kg, which is 1.0 in the design basis"
        )

    def test_a_limit_from_a_list_must_be_one_of_its_entries(self, tree):
        assert self._record(tree, value=0.004, unit="m", limit=0.01, key="plate_depth_m")[1] == []
        (problem,) = self._record(tree, value=0.004, unit="m", limit=0.02, key="plate_depth_m")[1]
        assert problem.kind == checker.INCONSISTENT
        assert "the limit 0.02 is said to be plate_depth_m, which is (0.005, 0.01)" in problem.text

    def test_a_range_built_around_a_key_is_not_compared(self, tree):
        """`within` limits are derived from the key (a tolerance band), not equal to it."""
        assert self._record(tree, limit=(0.8, 0.95), comparison="within")[1] == []

    def test_a_record_for_another_issue_of_the_basis_is_stale_and_nothing_more(self, tree):
        """Its limits are those of the basis it was computed for."""
        self._record(tree)
        changed = copy.deepcopy(BASIS)
        changed["plate_mass_max_kg"] = 1.1
        tree.write_basis(changed)
        assert _kinds(_one(tree)[1]) == [checker.STALE_BASIS]


class TestMalformedRecords:
    def _problems(self, tree, change=None, text=None):
        path = tree.passing()
        if text is not None:
            path.write_text(text, encoding="utf-8")
        else:
            _edit(path, change)
        study, problems = _one(tree)
        assert not study.counts
        return [problem.text for problem in problems if problem.kind == checker.MALFORMED]

    def test_not_json(self, tree):
        (text,) = self._problems(tree, text="{ not json")
        assert text.startswith("not JSON")

    def test_not_an_object(self, tree):
        assert self._problems(tree, text="[1, 2]") == ["not a JSON object"]

    def test_missing_fields_are_named(self, tree):
        def drop(data):
            del data["basis_sha256"], data["command"]

        assert self._problems(tree, drop) == ["missing ['basis_sha256', 'command']"]

    def test_rows_must_have_their_fields(self, tree):
        def spoil(data):
            del data["validation"][0]["tolerance"]
            del data["requirements"][0]["limit"]

        assert self._problems(tree, spoil) == [
            "validation row 1 lacks ['tolerance']", "requirements row 1 lacks ['limit']",
        ]

    def test_tables_must_be_lists_of_rows(self, tree):
        def spoil(data):
            data["validation"] = "none"
            data["input_hashes"] = []

        assert self._problems(tree, spoil) == [
            "'validation' must be a list of rows", "'input_hashes' must map paths to hashes",
        ]

    def test_a_record_of_a_later_schema_is_not_guessed_at(self, tree):
        (text,) = self._problems(tree, lambda data: data.update(schema_version=2))
        assert text == "schema_version 2: this checker reads versions up to 1"

    def test_the_record_must_sit_in_the_folder_of_its_item(self, tree):
        (text,) = self._problems(tree, lambda data: data.update(id="S02"))
        assert text == "the record says S02, its folder says S01"

    def test_one_item_has_one_record(self, tree):
        tree.passing("S01_first")
        tree.passing("S01_again")
        _, problems = results.check(tree.root)
        (problem,) = problems
        assert problem.kind == checker.MALFORMED
        assert problem.text == "S01 also has a record in studies/validation/S01_again/results.json"


class TestNamesTheBasisDoesNotKnow:
    def test_an_unknown_requirement(self, tree):
        record = tree.record()
        record.require("REQ-ZZZ-009", "q", value=1, unit="-", limit=2, comparison="<=")
        record.write()
        study, (problem,) = _one(tree)
        assert problem.kind == checker.UNKNOWN and problem.text == "unknown requirement REQ-ZZZ-009"
        assert study.verdict == checker.UNKNOWN

    def test_a_study_that_is_not_an_item_of_the_basis(self, tree):
        tree.record("S77_unplanned").write()
        (problem,) = _one(tree, "S77")[1]
        assert problem.text == "S77 is not a simulation of the design basis"

    def test_a_limit_that_names_a_key_the_basis_does_not_have(self, tree):
        record = tree.record()
        record.require("REQ-AAA-001", "mass", value=0.9, unit="kg", limit=1.0, comparison="<=",
                       key="plate_mass_limit_kg")
        record.write()
        (problem,) = _one(tree)[1]
        assert "names the key 'plate_mass_limit_kg', which is not a parameter" in problem.text

    def test_a_prediction_for_something_that_is_not_a_bench_test(self, tree):
        record = tree.record()
        record.predict("T-V1", "mass", 0.98, "kg")
        record.predict("S02", "mass", 0.98, "kg")
        record.predict("T-V9", "mass", 0.98, "kg")
        record.write()
        texts = [problem.text for problem in _one(tree)[1]]
        assert texts == [
            "prediction for 'S02', which is not a bench test of the design basis",
            "prediction for 'T-V9', which is not a bench test of the design basis",
        ]


class TestSelection:
    def test_an_item_without_a_record_is_a_problem_when_asked_for(self, tree):
        tree.passing("S01_first")
        studies, problems = results.check(tree.root, {"S01", "S02"})
        assert [study.item for study in studies] == ["S01"]
        (problem,) = problems
        assert (problem.kind, str(problem)) == (checker.MISSING, "S02: no results.json")

    def test_the_runner_of_an_item_is_found_by_its_folder(self, tree):
        script = tree.script("S01_first", "print('x')\n")
        assert results.find_runner(tree.root, "S01") == script
        with pytest.raises(results.ResultsError, match="S02: no study folder"):
            results.find_runner(tree.root, "S02")
        tree.script("S01_again", "print('y')\n")
        with pytest.raises(results.ResultsError, match="S01: 2 study folders"):
            results.find_runner(tree.root, "S01")


LEGACY_STUDY = """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from vp import Record, basis

    b = basis()
    rec = Record("S01", "A study as the first ones were written", __file__, quick="--quick" in sys.argv, seed=3)
    rec.input("depths", b["plate_depth_m"], source="design_basis.yaml plate_depth_m")
    rec.validate("closed form", value=2.0001, expected=2.0, tolerance=1e-3, reference="textbook")
    rec.validate("against zero", value=1e-6, expected=0.0, tolerance=1e-5)
    rec.require("REQ-AAA-001", "mass", value=0.98, unit="kg", limit=b["plate_mass_max_kg"], comparison="<=")
    rec.require("REQ-AAA-002", "field", value=0.069, unit="T", limit=(0.06, 0.07), comparison="within", note="n")
    rec.require("REQ-AAA-002", "gradient", value=1.1, unit="T/m")
    rec.output("table", [1, 2, 3])
    rec.figure("fig.png")
    rec.note("model only")
    rec.write()
"""


class TestRecordsOfTheFirstHelper:
    """The records that exist were written by the helper as it was before this package.

    ``data/legacy_vp.py`` is that file, unchanged. The study above uses only
    what it offered.
    """

    def _legacy_tree(self, tree):
        shutil.copy(DATA / "legacy_vp.py", tree.studies / "vp.py")
        return tree.script("S01_first", LEGACY_STUDY)

    def test_a_record_written_by_the_first_helper_is_accepted(self, tree):
        script = self._legacy_tree(tree)
        done = tree.run(script)
        assert done.returncode == 0, done.stderr
        data = json.loads((script.parent / "results.json").read_text(encoding="utf-8"))
        assert "schema_version" not in data and "input_hashes" not in data, "written by the old helper"
        study, problems = _one(tree)
        assert problems == []
        assert study.counts and study.verdict == "pass"
        assert study.data["schema_version"] == 0 and study.data["input_hashes"] == {}

    def test_the_shim_writes_the_same_fields_with_the_same_values(self, tree):
        script = self._legacy_tree(tree)
        assert tree.run(script).returncode == 0
        old = json.loads((script.parent / "results.json").read_text(encoding="utf-8"))
        shutil.copy(results.repo_root(DATA) / results.STUDIES / "vp.py", tree.studies / "vp.py")
        done = tree.run(script)
        assert done.returncode == 0, done.stderr
        new = json.loads((script.parent / "results.json").read_text(encoding="utf-8"))
        assert set(old) <= set(new), "a field of the old records is gone"
        for key in set(old) - {"runtime_s", "versions"}:
            assert new[key] == old[key], key
        assert new["versions"]["python"] == old["versions"]["python"]
        assert new["schema_version"] == 1
        assert list(new["input_hashes"]) == ["studies/validation/S01_first/run.py"]
        assert _one(tree)[1] == []

    def test_a_quick_run_of_the_first_helper_is_still_only_a_quick_run(self, tree):
        script = self._legacy_tree(tree)
        assert tree.run(script, "--quick").returncode == 0
        (problem,) = _one(tree)[1]
        assert problem.kind == checker.QUICK
