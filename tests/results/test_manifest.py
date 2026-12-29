"""The manifest: every item and every requirement of the basis, with what the records show."""
from __future__ import annotations

import copy
import json

import pytest

from nv_maser import results
from nv_maser.results import manifest

from .conftest import BASIS, OWNERS


def _items(built):
    return {row["id"]: row for row in built["items"]}


def _requirements(built):
    return {row["id"]: row for row in built["requirements"]}


class TestWithoutAnyRecord:
    def test_every_item_of_the_basis_is_listed_with_its_owner(self, tree):
        built = results.build(tree.root)
        items = _items(built)
        assert list(items) == list(BASIS["validation"])
        assert items["S01"] == {
            "id": "S01", "kind": "simulation", "what": "First study", "compute": "local-light",
            "owner": "pkg-one", "proves": ["REQ-AAA-001", "REQ-AAA-002"], "status": "open",
        }
        assert (items["S02"]["status"], items["S02"]["owner"]) == ("open", "pkg-two")
        assert (items["T-V1"]["status"], items["T-V1"]["owner"]) == ("bench test", "pkg-bench")

    def test_every_requirement_is_listed_as_open(self, tree):
        built = results.build(tree.root)
        rows = _requirements(built)
        assert list(rows) == list(BASIS["requirements"])
        assert {row["verdict"] for row in rows.values()} == {"open"}
        assert rows["REQ-AAA-001"]["simulations"] == ["S01"]
        assert rows["REQ-AAA-001"]["bench_tests"] == ["T-V1"]
        assert rows["REQ-AAA-001"]["results"] == []

    def test_the_summary_counts_what_the_basis_holds(self, tree):
        summary = results.build(tree.root)["summary"]
        assert summary == {
            "simulations": 2, "bench_tests": 1, "requirements": 3,
            "requirements_naming_an_item": 3, "simulations_with_a_record": 0,
            "simulations_passing": 0, "items_without_owner": [],
            "requirements_by_verdict": {"open": 3},
            "requirements_awaiting_bench": 1, "requirements_awaiting_elsewhere": 0,
            "results_from_unnamed_studies": 0,
        }

    def test_the_fields_of_the_first_manifest_are_kept(self, tree):
        built = results.build(tree.root)
        assert built["basis_sha256"] == results.basis_sha256(tree.root)
        assert built["basis_id"] == "TEST-BASIS-1"
        assert built["studies"] == [] and built["problems"] == []
        assert built["simulations_without_results"] == ["S01", "S02"]
        assert built["requirements_with_a_result"] == []


class TestWithRecords:
    def test_a_passing_simulation_does_not_close_a_requirement_that_names_a_bench_test(self, tree):
        """REQ-AAA-001 is verified by S01 and by the bench test T-V1. Nothing has been
        built, yet a passing S01 alone showed the requirement as "pass"."""
        tree.passing("S01_first", package="pkg-study")
        built = results.build(tree.root)
        item = _items(built)["S01"]
        assert item["status"] == "pass" and item["package"] == "pkg-study"
        assert (item["solver_checks"], item["results"], item["met"], item["not_met"]) == (1, 1, 1, 0)
        row = _requirements(built)["REQ-AAA-001"]
        assert row["verdict"] == "simulated: met"
        assert (row["awaiting"], row["awaiting_bench"], row["awaiting_elsewhere"]) == ([], ["T-V1"], [])
        assert row["results"] == [{
            "item": "S01", "quantity": "the quantity", "value": 0.9, "unit": "kg", "limit": 1.0,
            "comparison": "<=", "passed": True, "counts": True, "named": True,
        }]
        assert _requirements(built)["REQ-AAA-002"]["verdict"] == "open"
        assert built["summary"]["requirements_by_verdict"] == {"open": 2, "simulated: met": 1}
        assert built["simulations_without_results"] == ["S02"]
        assert built["requirements_with_a_result"] == ["REQ-AAA-001"]
        assert [study["id"] for study in built["studies"]] == ["S01"]

    def test_pass_needs_evidence_from_every_item_the_basis_names(self, tree):
        """REQ-BBB-001 names the simulation S02 and nothing else, so S02 can close it."""
        tree.passing("S02_second")
        row = _requirements(results.build(tree.root))["REQ-BBB-001"]
        assert row["verdict"] == "pass"
        assert (row["awaiting"], row["awaiting_bench"], row["awaiting_elsewhere"]) == ([], [], [])

    def _bench_only(self, tree):
        """The tree with REQ-CCC-001, which the basis gives to the bench test alone."""
        basis = copy.deepcopy(BASIS)
        basis["requirements"]["REQ-CCC-001"] = {
            "parameter": "Leakage", "value": "low", "tolerance": "-", "unit": "A",
            "basis": "test", "verified_by": ["T-V1"], "keys": [],
        }
        basis["validation"]["T-V1"]["proves"].append("REQ-CCC-001")
        tree.write_basis(basis)

    def test_a_simulation_row_cannot_close_a_requirement_the_basis_gives_to_the_bench(self, tree):
        """A judged row of any study turned a bench-only requirement into "pass"."""
        self._bench_only(tree)
        record = tree.record("S01_first")
        record.require("REQ-CCC-001", "leakage in the model", value=1e-9, unit="A", limit=1e-6, comparison="<=")
        record.write()
        built = results.build(tree.root)
        row = _requirements(built)["REQ-CCC-001"]
        assert row["verdict"] == "recorded, not judged"
        assert (row["simulations"], row["awaiting"], row["awaiting_bench"]) == ([], [], ["T-V1"])
        assert [(r["item"], r["passed"], r["named"]) for r in row["results"]] == [("S01", True, False)]
        assert built["problems"] == []
        assert built["summary"]["results_from_unnamed_studies"] == 1
        assert built["summary"]["requirements_awaiting_bench"] == 2
        lines, wrong = results.verify(tree.root)
        assert wrong == []
        assert any("1 result(s) come from a study the basis does not name" in line for line in lines)
        assert "[extra: S01 is not named for it]" in manifest.table(built)

    def test_a_row_from_a_study_the_basis_does_not_name_is_extra_evidence(self, tree):
        """REQ-BBB-001 is verified by S02. A passing row of S01 does not stand in for S02."""
        record = tree.record("S01_first")
        record.require("REQ-BBB-001", "noise seen in S01", value=300, unit="K", limit=325, comparison="<=")
        record.write()
        row = _requirements(results.build(tree.root))["REQ-BBB-001"]
        assert (row["verdict"], row["awaiting"]) == ("recorded, not judged", ["S02"])
        tree.passing("S02_second")
        row = _requirements(results.build(tree.root))["REQ-BBB-001"]
        assert (row["verdict"], row["awaiting"]) == ("pass", [])
        assert [r["named"] for r in row["results"]] == [False, True]

    def test_a_failing_row_from_a_study_the_basis_does_not_name_counts_against(self, tree):
        tree.passing("S02_second")
        record = tree.record("S01_first")
        record.require("REQ-BBB-001", "noise seen in S01", value=400, unit="K", limit=325, comparison="<=")
        record.write()
        assert _requirements(results.build(tree.root))["REQ-BBB-001"]["verdict"] == "not met"

    def _two_results(self, tree, first, second):
        one = tree.record("S01_first")
        one.require("REQ-AAA-002", "field in S01", unit="T", **first)
        one.write()
        two = tree.record("S02_second")
        two.require("REQ-AAA-002", "field in S02", unit="T", **second)
        two.write()
        return _requirements(results.build(tree.root))["REQ-AAA-002"]

    def test_a_requirement_is_proven_only_when_every_simulation_that_verifies_it_has_judged(self, tree):
        """REQ-AAA-002 is verified by S01 and S02. One passing row from S01 alone
        showed the requirement as "pass" while S02 had not run."""
        record = tree.record("S01_first")
        record.require("REQ-AAA-002", "field in S01", value=1.0, unit="T", limit=2.0, comparison="<=")
        record.write()
        row = _requirements(results.build(tree.root))["REQ-AAA-002"]
        assert row["verdict"] == "simulated: in part"
        assert row["awaiting"] == ["S02"]
        # A row that only informs is not a judgement either.
        other = tree.record("S02_second")
        other.require("REQ-AAA-002", "field in S02", value=1.5, unit="T")
        other.write()
        row = _requirements(results.build(tree.root))["REQ-AAA-002"]
        assert (row["verdict"], row["awaiting"]) == ("simulated: in part", ["S02"])
        other.require("REQ-AAA-002", "field in S02, judged", value=1.5, unit="T", limit=2.0, comparison="<=")
        other.write()
        row = _requirements(results.build(tree.root))["REQ-AAA-002"]
        assert (row["verdict"], row["awaiting"]) == ("pass", [])

    def test_a_simulation_recorded_in_the_other_repository_is_awaited_there(self, tree):
        """Its record cannot be read here, so the requirement is not closed here."""
        owners = copy.deepcopy(OWNERS)
        owners["items"]["S02"] = {"owner": "hw-pkg", "repository": "hardware"}
        tree.write_owners(owners)
        record = tree.record("S01_first")
        record.require("REQ-AAA-002", "field in S01", value=1.0, unit="T", limit=2.0, comparison="<=")
        record.write()
        row = _requirements(results.build(tree.root))["REQ-AAA-002"]
        assert (row["verdict"], row["awaiting"]) == ("simulated: met", [])
        assert (row["awaiting_elsewhere"], row["awaiting_bench"]) == (["S02"], [])
        assert results.build(tree.root)["summary"]["requirements_awaiting_elsewhere"] == 2  # REQ-BBB-001 too

    def test_one_failing_result_outweighs_a_passing_one(self, tree):
        row = self._two_results(
            tree, dict(value=1.0, limit=2.0, comparison="<="), dict(value=3.0, limit=2.0, comparison="<=")
        )
        assert row["verdict"] == "not met" and len(row["results"]) == 2

    def test_a_waived_failure_is_shown_as_waived_with_its_reason(self, tree):
        waivers = tree.folder("S02_second") / "waivers.json"
        waivers.write_text(json.dumps({"REQ-AAA-002": "CR-pkg-two-01"}), encoding="utf-8")
        row = self._two_results(
            tree, dict(value=1.0, limit=2.0, comparison="<="), dict(value=3.0, limit=2.0, comparison="<=")
        )
        assert row["verdict"] == "waived"
        assert [r.get("waiver") for r in row["results"]] == [None, "CR-pkg-two-01"]
        built = results.build(tree.root)
        assert _items(built)["S02"]["status"] == "pass with waivers"
        assert (_items(built)["S02"]["not_met"], _items(built)["S02"]["waived"]) == (1, 1)
        assert built["problems"] == []

    def test_results_without_a_limit_are_recorded_but_prove_nothing(self, tree):
        row = self._two_results(tree, dict(value=1.0), dict(value=3.0))
        assert row["verdict"] == "recorded, not judged"

    def test_the_rows_of_a_record_that_does_not_count_prove_nothing(self, tree):
        tree.passing("S01_first", quick=True)
        built = results.build(tree.root)
        row = _requirements(built)["REQ-AAA-001"]
        assert row["verdict"] == "open"
        assert [(r["passed"], r["counts"]) for r in row["results"]] == [(True, False)]
        assert _items(built)["S01"]["status"] == "quick run only"
        assert built["summary"]["simulations_passing"] == 0
        assert built["summary"]["simulations_with_a_record"] == 1
        assert len(built["problems"]) == 1

    def test_an_unreadable_record_is_an_item_with_a_problem(self, tree):
        path = tree.passing("S01_first")
        path.write_text("{", encoding="utf-8")
        built = results.build(tree.root)
        item = _items(built)["S01"]
        assert item["status"] == "malformed" and item["results"] == 0
        assert built["studies"] == []

    def test_the_key_of_a_limit_is_carried_into_the_manifest(self, tree):
        record = tree.record("S01_first")
        record.require("REQ-AAA-001", "mass", value=0.9, unit="kg", limit=1.0, comparison="<=",
                       key="plate_mass_max_kg")
        record.write()
        (result,) = _requirements(results.build(tree.root))["REQ-AAA-001"]["results"]
        assert result["limit_key"] == "plate_mass_max_kg"


class TestItIsDeterministic:
    def test_two_builds_are_the_same_text(self, tree):
        tree.passing("S01_first")
        first = manifest.dumps(results.build(tree.root))
        second = manifest.dumps(results.build(tree.root))
        assert first == second and first.endswith("}\n")
        assert json.loads(first)["schema_version"] == results.SCHEMA_VERSION

    def test_writing_gives_the_manifest_and_a_page_with_lf_endings(self, tree):
        tree.passing("S01_first", package="pkg-study")
        record = tree.record("S02_second")
        record.require("REQ-BBB-001", "noise", value=400, unit="K", limit=325, comparison="<=")
        record.write(machine="colab")
        built = results.build(tree.root)
        written = results.write_manifest(tree.root, built)
        assert [path.name for path in written] == ["MANIFEST.json", "RESULTS.md"]
        assert all(b"\r" not in path.read_bytes() for path in written)
        assert json.loads(written[0].read_text(encoding="utf-8")) == built
        page = written[1].read_text(encoding="utf-8")
        assert "1 of 3" not in page and "2 of 2 simulations" in page and "2 of 3 requirements" in page
        assert "| S01 | First study | pkg-study | pass | 1 | 1 | 1 | 0 |" in page
        assert "| S02 | Second study | pkg-two | requirement not met | 0 | 1 | 0 | 1 |" in page
        assert "| REQ-BBB-001 | Noise | S02 | not met |  | S02: noise = 400 K (<= 325) |" in page
        assert "| REQ-AAA-002 | Field | S01, S02 | open | S01, S02 |  |" in page
        assert "| REQ-AAA-001 | Mass | S01, T-V1 | simulated: met | T-V1 (bench) | S01: the quantity" in page
        assert "## Open problems" in page and "REQ-BBB-001 not met" in page
        assert "nothing has been built or measured" in page

    def test_the_page_marks_open_items_and_rows_that_do_not_count(self, tree):
        tree.passing("S01_first", quick=True)
        page = manifest.table(results.build(tree.root))
        assert "| S02 | Second study | pkg-two | open | | | | | |" in page
        assert "the quantity = 0.9 kg (<= 1.0) [does not count]" in page


class TestVerify:
    def test_open_items_are_reported_with_their_owner_and_are_not_an_error(self, tree):
        tree.passing("S01_first", package="pkg-study")
        lines, wrong = results.verify(tree.root)
        assert wrong == []
        text = "\n".join(lines)
        assert "2 simulation and 1 bench items listed" in text
        assert "3 of 3 requirements name at least one item" in text
        assert any(line.split()[:2] == ["S01", "pass"] and "pkg-study" in line for line in lines)
        assert any(line.split()[:2] == ["S02", "open"] and "owner pkg-two" in line for line in lines)
        assert "1 bench tests (T-V1 to T-V1) wait for hardware; procedures by pkg-bench" in text
        assert "requirements: 2 open, 1 simulated: met" in text
        assert "1 requirement(s) name a bench test and 0 a simulation recorded in another repository" in text

    def test_a_record_with_a_problem_is_wrong(self, tree):
        tree.passing("S01_first", quick=True)
        _, wrong = results.verify(tree.root)
        assert wrong == ["studies/validation/S01_first/results.json: only a quick run is recorded"]

    def test_an_item_without_an_owner_is_wrong(self, tree):
        owners = copy.deepcopy(OWNERS)
        del owners["items"]["S02"]
        tree.write_owners(owners)
        lines, wrong = results.verify(tree.root)
        assert wrong == ["items without an owner in studies/validation/owners.yaml: ['S02']"]
        assert any("S02" in line and "owner nobody" in line for line in lines)

    def test_a_requirement_that_names_no_item_is_wrong(self, tree):
        basis = copy.deepcopy(BASIS)
        basis["requirements"]["REQ-BBB-001"]["verified_by"] = []
        basis["validation"]["S02"]["proves"] = ["REQ-AAA-002"]
        tree.write_basis(basis)
        lines, wrong = results.verify(tree.root)
        assert "2 of 3 requirements name at least one item" in "\n".join(lines)
        assert wrong == ["requirements that name no validation item: ['REQ-BBB-001']"]

    def test_a_stored_manifest_must_be_the_one_the_tree_builds(self, tree):
        tree.passing("S01_first")
        results.write_manifest(tree.root, results.build(tree.root))
        assert results.verify(tree.root)[1] == []
        tree.passing("S02_second")
        (wrong,) = results.verify(tree.root)[1]
        assert "MANIFEST.json is not what this tree builds" in wrong
        assert "python -m nv_maser.results build --write" in wrong

    def test_an_item_recorded_in_the_other_repository_says_so(self, tree):
        owners = copy.deepcopy(OWNERS)
        owners["items"]["S02"] = {"owner": "hw-pkg", "repository": "hardware"}
        tree.write_owners(owners)
        built = results.build(tree.root)
        assert _items(built)["S02"]["status"] == "recorded elsewhere"
        lines, wrong = results.verify(tree.root)
        assert wrong == []
        assert any("S02" in line and "recorded elsewhere in the hardware repository" in line for line in lines)


class TestTheOwnersFile:
    def test_without_the_file_nobody_owns_anything(self, tree):
        (tree.studies / "owners.yaml").unlink()
        assert results.read_owners(tree.root) == {}
        assert results.build(tree.root)["summary"]["items_without_owner"] == ["S01", "S02", "T-V1"]

    @pytest.mark.parametrize("text", ["items: [1, 2]\n", "items: {S01: pkg}\n", "items: {S01: [a\n"])
    def test_a_file_that_is_no_table_is_an_error(self, tree, text):
        (tree.studies / "owners.yaml").write_text(text, encoding="utf-8")
        with pytest.raises(results.ResultsError, match="owners.yaml"):
            results.read_owners(tree.root)
