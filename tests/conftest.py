"""Markers of the test suite and the rule for external tools.

``slow``
    A test that takes longer than about 10 s. It still runs in the default
    gate; ``-m "not slow"`` leaves it out for a quick local run. A test must
    not recompute a validation study: it checks the committed record, and the
    runner of the item recomputes (``python -m nv_maser.results run <ITEM>``).

``needs_ngspice``, ``needs_ngsolve``, ``needs_gmsh``
    A test that needs a tool this machine may lack. Without the tool the
    test is skipped and says why. With ``NV_MASER_REQUIRE_TOOLS=1`` in the
    environment the same test fails instead: where the tools are expected
    (the cloud machine, a release check) a green run must not hide a solver
    that never ran.

A marker used in a test and not registered here fails a test of its own.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
from collections.abc import Callable, Mapping
from typing import Any

import pytest

REQUIRE_TOOLS_VARIABLE = "NV_MASER_REQUIRE_TOOLS"

#: marker -> (what the tool is and where it comes from, probe).
TOOLS: dict[str, tuple[str, Callable[[], bool]]] = {
    "needs_ngspice": (
        "the circuit simulator ngspice, as an executable on the PATH",
        lambda: shutil.which("ngspice") is not None,
    ),
    "needs_ngsolve": (
        "the Python package ngsolve (extra 'fem3d')",
        lambda: importlib.util.find_spec("ngsolve") is not None,
    ),
    "needs_gmsh": (
        "the Python package gmsh (extra 'sim')",
        lambda: importlib.util.find_spec("gmsh") is not None,
    ),
}
_MARKERS = {
    "slow": "takes longer than about 10 s; deselect with -m 'not slow'",
    **{name: f"needs {description}; skipped without it, a failure with {REQUIRE_TOOLS_VARIABLE}=1"
       for name, (description, _) in TOOLS.items()},
}


def pytest_configure(config: pytest.Config) -> None:
    for name, description in _MARKERS.items():
        config.addinivalue_line("markers", f"{name}: {description}")


def tool_available(marker: str) -> bool:
    return bool(TOOLS[marker][1]())


def missing_tools(item: Any, available: Callable[[str], bool] = tool_available) -> list[str]:
    """Descriptions of the tools that *item* needs and this machine lacks."""
    wanted = [mark.name for mark in item.iter_markers() if mark.name in TOOLS]
    return [TOOLS[name][0] for name in dict.fromkeys(wanted) if not available(name)]


def tools_required(environ: Mapping[str, str]) -> bool:
    return environ.get(REQUIRE_TOOLS_VARIABLE, "").strip().lower() in ("1", "true", "yes", "on")


def apply_tool_rule(
    item: Any,
    environ: Mapping[str, str],
    available: Callable[[str], bool] = tool_available,
) -> None:
    missing = missing_tools(item, available)
    if not missing:
        return
    lacking = "; ".join(missing)
    if tools_required(environ):
        pytest.fail(f"{REQUIRE_TOOLS_VARIABLE} is set and this machine lacks: {lacking}", pytrace=False)
    pytest.skip(f"needs {lacking} (set {REQUIRE_TOOLS_VARIABLE}=1 to make this a failure)")


def pytest_runtest_setup(item: pytest.Item) -> None:
    apply_tool_rule(item, os.environ, tool_available)
