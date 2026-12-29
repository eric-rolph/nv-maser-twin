"""``python -m nv_maser.results`` and the two shims in studies/validation."""
from __future__ import annotations

import importlib.util
import inspect
import json
import subprocess
import sys

import pytest

from nv_maser import results
from nv_maser.results.cli import main

from .conftest import DATA, REPO

STUDY = """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import helper
    from vp import BASIS_PATH, ROOT, Record, basis, basis_sha256

    limit = basis()["plate_mass_max_kg"]
    rec = Record("S01", "A study", __file__, quick="--quick" in sys.argv, package="pkg-one")
    rec.solver("closed form", "1")
    rec.validate("closed form", value=helper.TWO, expected=2.0, tolerance=1e-3)
    rec.require("REQ-AAA-001", "mass", value=float(MASS), unit="kg", limit=limit, comparison="<=",
                key="plate_mass_max_kg")
    rec.output("root_is_the_tree", ROOT == Path(__file__).resolve().parents[3])
    rec.output("basis_path", BASIS_PATH.relative_to(ROOT).as_posix())
    rec.output("hash", basis_sha256())
    rec.write()
    sys.exit(EXIT)
"""


def _study(tree, mass="0.9", exit_code="0"):
    (tree.folder("S01_first") / "helper.py").write_text("TWO = 2.0\n", encoding="utf-8", newline="\n")
    return tree.script("S01_first", STUDY.replace("MASS", mass).replace("EXIT", exit_code))


def _cli(tree, *arguments):
    return main(["--root", str(tree.root), *arguments])


class TestRun:
    def test_run_starts_the_runner_and_checks_its_record(self, tree, capfd):
        _study(tree)
        assert _cli(tree, "run", "S01") == 0
        out = capfd.readouterr().out
        assert "running python studies/validation/S01_first/run.py" in out
        assert "S01: pass; 1 validation checks, 1 requirement results" in out
        assert "1 studies, 0 open problems" in out
        data = json.loads((tree.studies / "S01_first" / "results.json").read_text(encoding="utf-8"))
        assert data["command"] == "python studies/validation/S01_first/run.py"
        assert data["outputs"] == {
            "root_is_the_tree": True, "basis_path": "docs/design-basis/design_basis.yaml",
            "hash": results.basis_sha256(tree.root),
        }
        assert data["solver"] == {"name": "closed form", "version": "1"}
        # The helper module beside the script is an input of the result.
        assert sorted(data["input_hashes"]) == [
            "studies/validation/S01_first/helper.py", "studies/validation/S01_first/run.py",
        ]

    def test_a_changed_helper_module_makes_the_record_stale(self, tree, capfd):
        _study(tree)
        assert _cli(tree, "run", "S01") == 0
        (tree.studies / "S01_first" / "helper.py").write_text("TWO = 2.0  # refined\n", encoding="utf-8")
        assert _cli(tree, "check", "S01") == 1
        assert "helper.py changed since the run; run it again" in capfd.readouterr().out

    def test_a_quick_run_is_passed_on_and_accepted_as_what_was_asked_for(self, tree, capfd):
        _study(tree)
        assert _cli(tree, "run", "S01", "--quick") == 0
        out = capfd.readouterr().out
        assert "run.py --quick" in out and "S01  quick run only" in out
        assert _cli(tree, "check", "S01") == 1, "a quick record does not pass the gate"
        assert "only a quick run is recorded" in capfd.readouterr().out

    def test_a_record_with_a_failing_row_exits_1(self, tree, capfd):
        _study(tree, mass="1.2")
        assert _cli(tree, "run", "S01") == 1
        assert "REQ-AAA-001 not met: mass = 1.2 kg (limit <= 1.0)" in capfd.readouterr().out
        assert _cli(tree, "check", "S01") == 1

    def test_the_exit_code_of_a_failing_runner_is_passed_on(self, tree, capfd):
        _study(tree, exit_code="3")
        assert _cli(tree, "run", "S01") == 3
        assert "S01: the runner exited with code 3" in capfd.readouterr().out

    def test_an_item_without_a_runner_is_an_error(self, tree, capsys):
        assert _cli(tree, "run", "S02") == 1
        assert "nv_maser.results: S02: no study folder" in capsys.readouterr().out


class TestCheck:
    def test_no_records_no_problems(self, tree, capsys):
        assert _cli(tree, "check") == 0
        assert capsys.readouterr().out.strip() == "0 studies, 0 open problems"

    def test_all_records_are_listed_one_line_each(self, tree, capsys):
        tree.passing("S01_first")
        tree.passing("S02_second", quick=True)
        capsys.readouterr()  # what the two writes printed
        assert _cli(tree, "check") == 1
        lines = capsys.readouterr().out.splitlines()
        assert lines[0].startswith("S01  pass ") and "checks  1  requirements  1 (met 1, not met 0)" in lines[0]
        assert lines[1].startswith("S02  quick run only ")
        assert lines[2] == "2 studies, 1 open problems"
        assert lines[3] == "  - studies/validation/S02_second/results.json: only a quick run is recorded"

    def test_naming_an_item_shows_its_rows(self, tree, capsys):
        record = tree.record("S01_first")
        record.validate("closed form", value=1.0005, expected=1.0, tolerance=1e-3)
        record.require("REQ-AAA-001", "mass", value=0.9, unit="kg", limit=1.0, comparison="<=")
        record.require("REQ-AAA-002", "field", value=0.07, unit="T")
        record.require("REQ-AAA-002", "peak", value=9.0, unit="T", limit=1.0, comparison="<=")
        record.write()
        (tree.folder("S01_first") / "waivers.json").write_text('{"REQ-AAA-002": "CR-1"}', encoding="utf-8")
        assert _cli(tree, "check", "S01") == 0
        out = capsys.readouterr().out
        assert "    ok   solver check: closed form: error 0.0005 (tolerance 0.001)" in out
        assert "    ok   REQ-AAA-001: mass = 0.9 kg (<= 1.0)" in out
        assert "    info REQ-AAA-002: field = 0.07 T" in out
        assert "    FAIL REQ-AAA-002: peak = 9.0 T (<= 1.0)  [waived]" in out

    def test_the_listing_shows_the_verdict_that_verify_shows(self, tree, capsys):
        """`check` listed a record that judges nothing as "pass"; `verify` called it
        "recorded, nothing judged"."""
        record = tree.record("S01_first")
        record.validate("closed form", value=1.0, expected=1.0, tolerance=1e-3)
        record.require("REQ-AAA-001", "pins that name it", value=2, unit="count")
        record.write()
        capsys.readouterr()
        assert _cli(tree, "check") == 0
        line = capsys.readouterr().out.splitlines()[0]
        assert line.startswith("S01  recorded, nothing judged ") and "requirements  1 (met 0, not met 0)" in line
        assert _cli(tree, "verify") == 0
        assert any(row.split()[:4] == ["S01", "recorded,", "nothing", "judged"] for row in capsys.readouterr().out.splitlines())
        # The first collector's line is kept by its shim: status of the record, as before.
        assert tree.run(tree.studies / "collect.py").stdout.startswith("S01  pass ")

    def test_a_solver_check_without_a_finite_number_is_listed_not_a_crash(self, tree, capsys):
        """`check S01` ended in a TypeError on the error the record stores as null."""
        record = tree.record("S01_first")
        record.validate("closed form", value=float("nan"), expected=1.0, tolerance=1e-3)
        record.validate("another", value=1.0, expected=1.0, tolerance=1e-3)
        record.write()
        assert _cli(tree, "check", "S01") == 1
        out = capsys.readouterr().out
        assert "    FAIL solver check: closed form: no finite error (tolerance 0.001)" in out
        assert "    ok   solver check: another: error 0 (tolerance 0.001)" in out
        assert "solver check failed: closed form" in out

    def test_an_item_without_a_record_exits_1(self, tree, capsys):
        assert _cli(tree, "check", "S02") == 1
        assert "S02: no results.json" in capsys.readouterr().out

    def test_an_unreadable_record_is_listed_as_such(self, tree, capsys):
        tree.passing("S01_first").write_text("{", encoding="utf-8")
        assert _cli(tree, "check") == 1
        assert "S01  unreadable" in capsys.readouterr().out


class TestBuildAndVerify:
    def test_build_prints_the_page_and_writes_nothing(self, tree, capsys):
        tree.passing("S01_first")
        assert _cli(tree, "build") == 0
        assert "# Validation studies: results" in capsys.readouterr().out
        assert not (tree.studies / "MANIFEST.json").exists()

    def test_build_write_stores_both_files(self, tree, capsys):
        tree.passing("S01_first")
        assert _cli(tree, "build", "--write") == 0
        out = capsys.readouterr().out
        assert "wrote studies/validation/MANIFEST.json" in out
        assert "wrote studies/validation/RESULTS.md" in out
        assert _cli(tree, "verify") == 0

    def test_verify_lists_what_is_open_and_exits_0(self, tree, capsys):
        tree.passing("S01_first")
        assert _cli(tree, "verify") == 0
        out = capsys.readouterr().out
        assert "2 simulation and 1 bench items listed" in out
        assert "the manifest is consistent; open items are listed with their owners" in out

    def test_verify_exits_1_on_a_problem(self, tree, capsys):
        tree.passing("S01_first", quick=True)
        assert _cli(tree, "verify") == 1
        assert "1 problem(s):" in capsys.readouterr().out

    def test_a_folder_that_is_no_source_tree_is_an_error(self, tmp_path, capsys):
        assert main(["--root", str(tmp_path), "check"]) == 1
        out = capsys.readouterr().out
        assert "nv_maser.results:" in out and "is not a source tree" in out

    def test_without_root_the_tree_is_found_from_the_working_directory(self, tree, monkeypatch, capsys):
        tree.passing("S01_first")
        monkeypatch.chdir(tree.folder("S01_first"))
        assert main(["check"]) == 0
        assert capsys.readouterr().out.splitlines()[-1] == "1 studies, 0 open problems"


@pytest.mark.parametrize("program", [["-m", "nv_maser.results", "--root", "ROOT", "check", "S01"], ["COLLECT"]])
def test_text_the_console_cannot_encode_is_escaped_not_a_crash(tree, program):
    """On a console with a legacy code page a title with an ohm sign ended the
    command in a UnicodeEncodeError, with the exit code of "problems found"."""
    import os

    record = results.Record("S01", "Coil resistance in \u03a9, limit \u2264 1", tree.folder("S01_first") / "run.py",
                            root=tree.root)
    record.require("REQ-AAA-001", "resistance in \u03a9", value=0.9, unit="\u03a9", limit=1.0, comparison="<=")
    (tree.folder("S01_first") / "run.py").write_text("# the study\n", encoding="utf-8", newline="\n")
    record.write()
    arguments = [{"ROOT": str(tree.root), "COLLECT": str(tree.studies / "collect.py")}.get(a, a) for a in program]
    done = subprocess.run(
        [sys.executable, *arguments], cwd=tree.root, capture_output=True, timeout=120,
        env=dict(os.environ, PYTHONIOENCODING="cp1252"),
    )
    out = done.stdout.decode("cp1252")
    assert done.returncode == 0, done.stderr.decode("cp1252", "replace")
    assert "Coil resistance in \\u03a9, limit \\u2264 1" in out
    assert out.splitlines()[-1].startswith("1 studies, 0 open problems")


def test_the_module_runs_as_a_program():
    done = subprocess.run(
        [sys.executable, "-m", "nv_maser.results", "verify"],
        capture_output=True, text=True, timeout=300, cwd=REPO,
    )
    assert done.returncode in (0, 1), done.stderr
    assert "simulation and" in done.stdout and "bench items listed" in done.stdout


# ── the shims in studies/validation ──────────────────────────────────────────


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestTheHelperOfTheStudiesIsAShim:
    """Studies written against the first helper must run unchanged."""

    @pytest.fixture(scope="class")
    def old(self):
        return _load(DATA / "legacy_vp.py", "legacy_vp_for_signatures")

    @pytest.fixture(scope="class")
    def new(self):
        return _load(REPO / results.STUDIES / "vp.py", "vp_shim_for_signatures")

    def test_every_public_name_of_the_first_helper_is_still_there(self, old, new):
        names = [
            name for name, value in vars(old).items()
            if not name.startswith("_") and not inspect.ismodule(value)
            and name not in ("annotations", "Path")  # imported there, not offered
        ]
        assert {"Record", "basis", "basis_sha256", "ROOT", "BASIS_PATH", "COMPARISONS"} <= set(names)
        assert [name for name in names if not hasattr(new, name)] == []
        assert new.COMPARISONS == old.COMPARISONS

    def test_root_and_basis_path_are_those_of_the_tree_the_shim_lies_in(self, new):
        assert new.ROOT == REPO
        assert new.BASIS_PATH == REPO / "docs" / "design-basis" / "design_basis.yaml"
        assert new.basis_sha256() == results.basis_sha256(REPO)
        assert new.basis()["requirements"]

    @pytest.mark.parametrize(
        "method", ["__init__", "input", "validate", "require", "output", "figure", "note", "status", "write"]
    )
    def test_every_method_takes_the_old_arguments_in_the_old_order(self, old, new, method):
        before = inspect.signature(getattr(old.Record, method)).parameters
        after = inspect.signature(getattr(new.Record, method)).parameters
        positional = [n for n, p in after.items() if p.kind is not inspect.Parameter.KEYWORD_ONLY]
        assert positional[: len(before)] == list(before), "an argument moved or was renamed"
        for name, parameter in before.items():
            assert after[name].default == parameter.default, f"{method}({name}) changed its default"
        added = [n for n in after if n not in before]
        assert all(after[n].kind is inspect.Parameter.KEYWORD_ONLY for n in added), added

    def test_the_shim_holds_no_logic_of_its_own(self, new):
        assert issubclass(new.Record, results.Record)
        own = [name for name, value in vars(new.Record).items() if inspect.isfunction(value)]
        assert own == ["__init__"]


class TestTheCollectorIsAShim:
    def _collect(self, tree, *arguments):
        return tree.run(tree.studies / "collect.py", *arguments)

    def test_it_prints_the_table_and_counts_what_is_missing(self, tree):
        tree.passing("S01_first")
        done = self._collect(tree)
        assert done.returncode == 0, done.stderr
        lines = done.stdout.splitlines()
        assert lines[0].startswith("S01  pass")
        assert lines[-1] == "1 studies, 0 open problems, 1 simulations without results"

    def test_check_exits_1_only_with_the_flag(self, tree):
        tree.passing("S01_first", quick=True)
        assert self._collect(tree).returncode == 0
        done = self._collect(tree, "--check")
        assert done.returncode == 1
        assert "  - studies/validation/S01_first/results.json: only a quick run is recorded" in done.stdout

    def test_only_looks_at_the_named_studies(self, tree):
        tree.passing("S01_first", quick=True)
        tree.passing("S02_second")
        done = self._collect(tree, "--check", "--only", "S02")
        assert done.returncode == 0
        assert done.stdout.splitlines()[-1] == "1 studies, 0 open problems"
        done = self._collect(tree, "--check", "--only", "S01,S02")
        assert done.returncode == 1 and "2 studies, 1 open problems" in done.stdout

    def test_write_stores_the_manifest_and_the_page(self, tree):
        tree.passing("S01_first")
        assert not (tree.studies / "MANIFEST.json").exists()
        assert self._collect(tree, "--write").returncode == 0
        stored = json.loads((tree.studies / "MANIFEST.json").read_text(encoding="utf-8"))
        assert stored == results.build(tree.root)
        assert (tree.studies / "RESULTS.md").read_text(encoding="utf-8").startswith("# Validation studies")


def test_the_report_of_the_collector(tree):
    from nv_maser.results import cli

    tree.passing("S01_first")
    tree.passing("S02_second", quick=True)
    studies, problems = results.check(tree.root)
    lines = cli.report(studies, problems, missing=0)
    assert len(lines) == 4
    assert lines[2] == "2 studies, 1 open problems, 0 simulations without results"
    assert lines[3] == "  - studies/validation/S02_second/results.json: only a quick run is recorded"
    assert cli.report(studies[:1], [])[-1] == "1 studies, 0 open problems"


class TestTheShimAgainstTheFirstCollector:
    """``data/legacy_collect.py`` is the collector as it was before this package.

    On the problems both know (stale basis, quick run, failed solver check,
    unmet and waived requirements, an unknown requirement) the two must list
    the same records and the same open problems, with the same exit code.
    """

    def _populate(self, tree):
        tree.passing("S01_first", quick=True)
        record = tree.record("S02_second")
        record.validate("closed form", value=1.5, expected=1.0, tolerance=0.01)
        record.require("REQ-BBB-001", "noise", value=400, unit="K", limit=325, comparison="<=")
        record.require("REQ-AAA-002", "field", value=3.0, unit="T", limit=2.0, comparison="<=")
        record.require("REQ-ZZZ-001", "unknown", value=1, unit="-")
        record.write()
        (tree.folder("S02_second") / "waivers.json").write_text('{"REQ-AAA-002": "CR-1"}', encoding="utf-8")

    def _both(self, tree, *arguments):
        import shutil

        shutil.copy(DATA / "legacy_collect.py", tree.studies / "legacy_collect.py")
        old = tree.run(tree.studies / "legacy_collect.py", *arguments)
        new = tree.run(tree.studies / "collect.py", *arguments)
        assert old.stderr == "" and new.stderr == "", (old.stderr, new.stderr)
        return old, new

    @pytest.mark.parametrize("arguments", [(), ("--check",), ("--check", "--only", "S01"), ("--check", "--only", "S02,S09")])
    def test_same_lines_and_same_exit_code(self, tree, arguments):
        self._populate(tree)
        old, new = self._both(tree, *arguments)
        assert new.returncode == old.returncode
        self._same_report(new.stdout, old.stdout)

    @staticmethod
    def _same_report(new: str, old: str) -> None:
        """The same table and summary; the same open problems, in whatever order."""
        def split(text):
            lines = text.splitlines()
            problems = sorted(line for line in lines if line.startswith("  - "))
            return [line for line in lines if not line.startswith("  - ")], problems

        assert split(new) == split(old)

    def test_a_stale_basis_is_reported_by_both(self, tree):
        import copy

        from .conftest import BASIS

        tree.passing("S01_first")
        changed = copy.deepcopy(BASIS)
        changed["plate_mass_max_kg"] = 2.0
        tree.write_basis(changed)
        old, new = self._both(tree, "--check")
        assert new.returncode == old.returncode == 1
        self._same_report(new.stdout, old.stdout)
        assert "computed for another version of design_basis.yaml" in new.stdout
