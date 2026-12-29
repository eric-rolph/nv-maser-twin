"""The records this package commits (S22, S23), the owners table and the two runners.

A record that is stale against the design basis or its input files is the
business of ``python -m nv_maser.results check`` and of the step that
re-issues the basis, not of this test suite: the tests here accept staleness
and nothing else.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys

import pytest
import yaml

from nv_maser import basis, results
from nv_maser.results import checker, manifest

from .conftest import REPO

STUDIES = REPO / results.STUDIES


@pytest.fixture(scope="module")
def studies():
    found, _ = results.check(REPO)
    return {study.item: study for study in found}


def _other_than_stale(study):
    return [str(problem) for problem in study.problems if problem.kind != checker.STALE]


def _is_current(study):
    return not study.problems


def _runner(item):
    path = results.find_runner(REPO, item)
    name = f"runner_of_{item}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


class TestS22:
    def test_the_record_is_sound(self, studies):
        study = studies["S22"]
        assert _other_than_stale(study) == []
        assert study.data["schema_version"] == results.SCHEMA_VERSION
        assert study.data["package"] == "twin-basis" and study.data["quick"] is False
        assert study.data["status"] == "pass"
        if _is_current(study):
            assert study.verdict == "pass" and study.counts

    def test_it_has_a_row_for_every_requirement_the_basis_gives_to_s22(self, studies):
        rows = studies["S22"].data["requirements"]
        recorded = {row["id"] for row in rows}
        if _is_current(studies["S22"]):
            assert recorded == set(basis.validation("S22").proves)
        judged = {row["id"] for row in rows if row["passed"] is not None}
        assert recorded - judged == {"REQ-TWN-005"}, "only the twin's own calculator is still open"
        assert all(row["passed"] for row in rows if row["passed"] is not None)

    def test_every_limit_names_its_basis_key_or_is_a_count_of_failures(self, studies):
        for row in studies["S22"].data["requirements"]:
            if row["comparison"] == "info":
                continue
            assert "limit_key" in row or row["limit"] == 0, row["quantity"]

    def test_the_solver_checks_are_those_of_the_three_chief_scripts(self, studies):
        checks = studies["S22"].data["validation"]
        names = [row["name"] for row in checks]
        for script in ("c1", "c2", "c3"):
            assert f"{script}: the script ran to its end (exit code)" in names
            assert any(name.startswith(f"{script}: a second run reproduces") for name in names)
        assert all(row["passed"] for row in checks)
        assert len(checks) > 20

    def test_it_states_what_it_is_not(self, studies):
        notes = " ".join(studies["S22"].data["notes"])
        assert "Nothing was built or measured" in notes
        assert "REQ-TWN-005 is recorded and not judged" in notes

    def test_predictions_are_for_bench_tests_of_the_basis(self, studies):
        tests = {row["test"] for row in studies["S22"].data["bench_predictions"]}
        assert tests and all(basis.validation(test).kind == "bench" for test in tests)


class TestTheRunnerOfS22:
    @pytest.fixture(scope="class")
    def runner(self):
        return _runner("S22")

    def test_the_committed_files_of_a_folder_are_put_back_exactly(self, runner, tmp_path):
        (tmp_path / "sub").mkdir()
        (tmp_path / "results.json").write_bytes(b'{"a": 1}')
        (tmp_path / "sub" / "figure.png").write_bytes(b"\x89PNG")
        (tmp_path / "__pycache__").mkdir()
        (tmp_path / "__pycache__" / "x.pyc").write_bytes(b"cache")
        before = runner.snapshot(tmp_path)
        assert sorted(path.name for path in before) == ["figure.png", "results.json"]
        (tmp_path / "results.json").write_bytes(b'{"a": 2}')
        (tmp_path / "sub" / "figure.png").unlink()
        (tmp_path / "new.txt").write_text("left behind", encoding="utf-8")
        runner.restore(tmp_path, before)
        assert runner.snapshot(tmp_path) == before
        assert not (tmp_path / "new.txt").exists()
        assert (tmp_path / "__pycache__" / "x.pyc").exists(), "caches are not its business"

    def test_the_largest_relative_difference_of_two_results(self, runner):
        stored = {"a": [1.0, 2.0], "b": {"c": 10.0, "text": "x", "flag": True}, "runtime_s": 5.0}
        same = json.loads(json.dumps(stored))
        same["runtime_s"] = 99.0
        assert runner.largest_difference(same, stored) == 0.0
        moved = json.loads(json.dumps(stored))
        moved["b"]["c"] = 10.1
        assert runner.largest_difference(moved, stored) == pytest.approx(0.1 / 10.1)
        for change in (
            lambda d: d["a"].append(3.0), lambda d: d.pop("b"), lambda d: d["b"].update(text="y"),
            lambda d: d["b"].update(flag=False), lambda d: d["b"].update(c="ten"),
            lambda d: d.update(a="list no more"),
        ):
            other = json.loads(json.dumps(stored))
            change(other)
            assert runner.largest_difference(other, stored) == math.inf

    def test_every_check_of_the_chief_scripts_has_a_tolerance_rule(self, runner):
        """A check without a rule would be judged with the default tolerance."""
        described = []
        for name, key in (("c1", "V_validation"), ("c2", "V_validation")):
            described += [row["check"] for row in runner.committed(name)[key]]
        assert described
        unmatched = [text for text in described if runner.tolerance_for(text)[1].startswith("no rule")]
        assert unmatched == []
        assert runner.tolerance_for("something new") == (runner.UNMATCHED_TOLERANCE, "no rule for this check: default tolerance")
        assert runner.worst([-0.03, 0.01]) == 0.03 and runner.worst(-0.02) == 0.02

    def test_the_tolerances_are_tighter_than_the_agreement_they_ask_for_is_loose(self, runner):
        assert runner.YAML_TOLERANCE < 0.05 and runner.REPRODUCTION_TOLERANCE <= 1e-6
        assert all(0 < tolerance <= 0.05 for _, tolerance, _ in runner.TOLERANCES)


class TestS23:
    def test_the_record_is_sound(self, studies):
        study = studies["S23"]
        assert _other_than_stale(study) == []
        assert study.data["package"] == "twin-basis" and study.data["quick"] is False

    def test_it_reports_every_requirement_of_s23_with_its_owner(self, studies):
        study = studies["S23"]
        table = study.data["outputs"]["requirements"]
        if _is_current(study):
            assert set(table) == set(basis.validation("S23").proves)
        owners = {row["owner"] for row in manifest.read_owners(REPO).values()}
        for requirement, entry in table.items():
            assert entry["state"] in ("open", "pinned in part", "complete"), requirement
            assert entry["owner"].startswith("twin-") or entry["owner"] in owners
            if entry["state"] != "complete":
                assert entry["open"], f"{requirement}: say what is open"

    def test_nothing_is_judged_before_its_owner_calls_it_complete(self, studies):
        study = studies["S23"]
        table = study.data["outputs"]["requirements"]
        complete = {requirement for requirement, entry in table.items() if entry["state"] == "complete"}
        judged = {row["id"] for row in study.data["requirements"] if row["passed"] is not None}
        assert judged == complete
        if not complete and _is_current(study):
            assert study.verdict == checker.NOTHING_JUDGED

    def test_no_pin_failed_and_no_mutant_survived_when_it_ran(self, studies):
        outputs = studies["S23"].data["outputs"]
        assert outputs["pins"] and outputs["pins_failing"] == []
        assert outputs["pins_with_surviving_mutants"] == []
        assert outputs["tests"]["failed"] == 0 and outputs["tests"]["passed"] > 0

    def test_the_plan_names_requirements_of_the_basis(self):
        plan = yaml.safe_load((STUDIES / "S23_regression" / "requirements.yaml").read_text(encoding="utf-8"))
        loaded = basis.load()
        assert plan and all(requirement in loaded.requirements for requirement in plan)
        for requirement, entry in plan.items():
            assert set(entry) == {"owner", "complete", "open"}, requirement
            assert isinstance(entry["complete"], bool)


class TestTheManifestOfThisRepository:
    def test_every_simulation_of_the_basis_has_an_owner(self):
        owners = manifest.read_owners(REPO)
        loaded = basis.load()
        simulations = [i for i, item in loaded.validation.items() if item.kind == "simulation"]
        assert [item for item in simulations if item not in owners] == []
        assert "default-bench" in owners
        strangers = [item for item in owners if item not in loaded.validation and not item.startswith("default-")]
        assert strangers == [], "owners.yaml names items the basis does not have"

    def test_it_lists_what_the_basis_holds(self):
        built = results.build(REPO)
        loaded = basis.load()
        kinds = [item.kind for item in loaded.validation.values()]
        summary = built["summary"]
        assert summary["simulations"] == kinds.count("simulation")
        assert summary["bench_tests"] == kinds.count("bench")
        assert summary["requirements"] == len(loaded.requirements)
        assert summary["requirements_naming_an_item"] == len(loaded.requirements)
        assert summary["items_without_owner"] == []
        assert [row["id"] for row in built["items"]] == list(loaded.validation)
        assert [row["id"] for row in built["requirements"]] == list(loaded.requirements)
