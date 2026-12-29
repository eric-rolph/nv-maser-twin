"""tests/conftest.py: the markers of the suite and the rule for external tools.

A test that needs a tool this machine may lack carries its marker. Without
the tool the test is skipped with the reason; with ``NV_MASER_REQUIRE_TOOLS=1``
(the cloud machine, a release check) the same test fails instead, so that a
green run cannot hide a solver that never ran.
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from .. import conftest
from .._repo_files import repo_files

REPO = Path(__file__).resolve().parents[2]


class _Item:
    """What the hook reads of a test item."""

    def __init__(self, *markers: str) -> None:
        self._markers = markers

    def iter_markers(self):
        return [getattr(pytest.mark, name).mark for name in self._markers]


def test_the_markers_are_registered(pytestconfig):
    registered = {line.split(":")[0].strip() for line in pytestconfig.getini("markers")}
    assert {"slow", "needs_ngspice", "needs_ngsolve", "needs_gmsh"} <= registered
    assert set(conftest.TOOLS) == {"needs_ngspice", "needs_ngsolve", "needs_gmsh"}


def test_every_marker_the_tests_use_is_registered(pytestconfig):
    """A misspelt marker (needs_ngspise) would run the test without its tool rule."""
    registered = {line.split(":")[0].split("(")[0].strip() for line in pytestconfig.getini("markers")}
    used: dict[str, str] = {}
    for name in repo_files(REPO, ".py"):
        if not name.startswith("tests/"):
            continue
        text = (REPO / name).read_text(encoding="utf-8")
        for marker in re.findall(r"pytest\.mark\.([a-z_][a-z0-9_]*)", text):
            used.setdefault(marker, name)
    unknown = {marker: where for marker, where in used.items() if marker not in registered}
    assert not unknown, f"register the marker in tests/conftest.py: {unknown}"


class TestTheToolRule:
    def test_a_test_without_a_tool_marker_always_runs(self):
        assert conftest.missing_tools(_Item("slow", "parametrize"), available=lambda name: False) == []
        conftest.apply_tool_rule(_Item("slow"), environ={}, available=lambda name: False)

    def test_a_present_tool_lets_the_test_run(self):
        item = _Item("needs_gmsh", "needs_ngspice")
        assert conftest.missing_tools(item, available=lambda name: True) == []
        conftest.apply_tool_rule(item, environ={"NV_MASER_REQUIRE_TOOLS": "1"}, available=lambda name: True)

    def test_a_missing_tool_skips_with_the_reason(self):
        with pytest.raises(pytest.skip.Exception) as skipped:
            conftest.apply_tool_rule(_Item("needs_ngsolve"), environ={}, available=lambda name: False)
        reason = str(skipped.value)
        assert "ngsolve" in reason and "NV_MASER_REQUIRE_TOOLS=1" in reason

    @pytest.mark.parametrize("value", ["1", "true", "YES", "on"])
    def test_with_the_variable_set_a_missing_tool_is_a_failure(self, value):
        with pytest.raises(pytest.fail.Exception) as failed:
            conftest.apply_tool_rule(
                _Item("needs_ngspice", "needs_gmsh"), environ={"NV_MASER_REQUIRE_TOOLS": value},
                available=lambda name: name == "needs_gmsh",
            )
        assert "ngspice" in str(failed.value) and "gmsh" not in str(failed.value)

    @pytest.mark.parametrize("value", ["", "0", "false", "no", "off"])
    def test_the_variable_can_be_switched_off(self, value):
        with pytest.raises(pytest.skip.Exception):
            conftest.apply_tool_rule(
                _Item("needs_gmsh"), environ={"NV_MASER_REQUIRE_TOOLS": value}, available=lambda name: False
            )

    def test_every_missing_tool_is_named(self):
        missing = conftest.missing_tools(_Item("needs_gmsh", "needs_ngsolve"), available=lambda name: False)
        assert len(missing) == 2

    def test_the_real_probes_answer_without_raising(self):
        for marker in conftest.TOOLS:
            assert conftest.tool_available(marker) in (True, False)

    def test_the_hook_applies_the_rule(self, monkeypatch):
        monkeypatch.setattr(conftest, "tool_available", lambda name: False)
        monkeypatch.delenv("NV_MASER_REQUIRE_TOOLS", raising=False)
        with pytest.raises(pytest.skip.Exception):
            conftest.pytest_runtest_setup(_Item("needs_gmsh"))
        monkeypatch.setenv("NV_MASER_REQUIRE_TOOLS", "1")
        with pytest.raises(pytest.fail.Exception):
            conftest.pytest_runtest_setup(_Item("needs_gmsh"))
        conftest.pytest_runtest_setup(_Item("slow"))


class TestExtras:
    """The solver packages of the validation studies are optional extras."""

    @staticmethod
    def _extras() -> dict[str, list[str]]:
        pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
        return pyproject["project"]["optional-dependencies"]

    @staticmethod
    def _names(requirements: list[str]) -> set[str]:
        return {re.split(r"[<>=~!\[ ]", requirement, maxsplit=1)[0].lower() for requirement in requirements}

    def test_sim_and_fem3d_hold_the_solver_packages(self):
        extras = self._extras()
        assert self._names(extras["sim"]) == {"scikit-fem", "qutip", "gmsh", "meshio", "trimesh"}
        assert self._names(extras["fem3d"]) == {"ngsolve"}

    def test_the_test_and_dev_extras_do_not_pull_them_in(self):
        """CI installs `test`; the solvers are for the studies and the cloud machine."""
        extras = self._extras()
        for extra in ("test", "dev", "lint"):
            assert "sim" not in " ".join(extras[extra]) and "fem3d" not in " ".join(extras[extra])
            assert not self._names(extras[extra]) & (self._names(extras["sim"]) | self._names(extras["fem3d"]))

    def test_each_tool_marker_names_how_to_get_its_tool(self):
        for marker, (description, _) in conftest.TOOLS.items():
            assert marker.removeprefix("needs_") in description
