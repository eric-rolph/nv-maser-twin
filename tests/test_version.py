"""One version, declared once in pyproject.toml, reported everywhere.

Before: GitHub release v1.0.0, package metadata 0.1.0, ``__version__`` 0.1.0
typed a second time, and the API reporting a hard-coded "1.0.0".
"""
from __future__ import annotations

import re
from importlib.metadata import version as installed_version
from pathlib import Path

import pytest
from packaging.version import Version

import nv_maser

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src" / "nv_maser"


def _declared_version() -> str:
    """The version in pyproject.toml, read without a TOML library."""
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    project = text.split("[project]", 1)[1].split("\n[", 1)[0]
    match = re.search(r'^version\s*=\s*"([^"]+)"\s*$', project, re.M)
    assert match, "pyproject.toml [project] must declare a static version"
    return match.group(1)


def test_installed_metadata_matches_pyproject():
    assert installed_version("nv-maser-twin") == _declared_version(), (
        "The installed package metadata is stale. Reinstall after changing "
        'pyproject.toml: pip install --no-deps -e .'
    )


def test_dunder_version_is_the_installed_version():
    assert nv_maser.__version__ == installed_version("nv-maser-twin")


def test_api_reports_the_installed_version():
    pytest.importorskip("fastapi")
    from nv_maser.api.server import app

    assert app.version == installed_version("nv-maser-twin")


def test_no_version_number_is_typed_into_the_source():
    """A literal version in the code is a second source that goes stale."""
    pattern = re.compile(r"""version\w*\s*=\s*["']\d+\.\d+""", re.IGNORECASE)
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{path.relative_to(REPO).as_posix()}:{number}: {line.strip()}")
    assert not offenders, "read importlib.metadata instead:\n" + "\n".join(offenders)


def test_version_is_valid_and_not_behind_the_last_release():
    """The repository's last tag is v1.0.0; the package said 0.1.0."""
    assert Version(_declared_version()) > Version("1.0.0")
