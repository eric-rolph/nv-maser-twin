"""A small source tree with its own design basis, for the tests of the records.

The tests of nv_maser.results must not depend on the real design basis (its
values and counts change when it is re-issued), so they build a tree with
three requirements, two simulations and one bench test.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

from nv_maser import results

REPO = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data"

BASIS = {
    "schema_version": 1,
    "basis_id": "TEST-BASIS-1",
    "plate_mass_max_kg": 1.0,
    "plate_depth_m": [0.005, 0.01],
    "requirements": {
        "REQ-AAA-001": {
            "parameter": "Mass", "value": "1.0 max", "tolerance": "max", "unit": "kg",
            "basis": "test", "verified_by": ["S01", "T-V1"], "keys": ["plate_mass_max_kg"],
        },
        "REQ-AAA-002": {
            "parameter": "Field", "value": "as the table", "tolerance": "-", "unit": "T",
            "basis": "test", "verified_by": ["S01", "S02"], "keys": [],
        },
        "REQ-BBB-001": {
            "parameter": "Noise", "value": "low", "tolerance": "-", "unit": "K",
            "basis": "test", "verified_by": ["S02"], "keys": [],
        },
    },
    "validation": {
        "S01": {"what": "First study", "method": "closed form", "compute": "local-light",
                "proves": ["REQ-AAA-001", "REQ-AAA-002"]},
        "S02": {"what": "Second study", "method": "finite elements", "compute": "colab",
                "proves": ["REQ-AAA-002", "REQ-BBB-001"]},
        "T-V1": {"what": "Weighing", "method": "scale", "compute": "bench",
                 "proves": ["REQ-AAA-001"]},
    },
}
OWNERS = {
    "items": {
        "S01": {"owner": "pkg-one"},
        "S02": {"owner": "pkg-two", "port": "pkg-port"},
        "default-bench": {"owner": "pkg-bench", "repository": "hardware"},
    }
}


class Tree:
    """A source tree in a temporary folder."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.studies = root / results.STUDIES
        self.basis_file = root / results.BASIS_RELATIVE_PATH

    def write_basis(self, data: dict, newline: str = "\n") -> None:
        self.basis_file.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(data, sort_keys=False)
        self.basis_file.write_text(text, encoding="utf-8", newline=newline)

    def write_owners(self, data: dict) -> None:
        text = yaml.safe_dump(data, sort_keys=False)
        (self.studies / "owners.yaml").write_text(text, encoding="utf-8", newline="\n")

    def folder(self, name: str) -> Path:
        path = self.studies / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def record(self, name: str = "S01_first", **arguments) -> results.Record:
        """A Record of the study folder *name*, with an empty run.py as its script."""
        script = self.folder(name) / "run.py"
        if not script.exists():
            script.write_text("# the study\n", encoding="utf-8", newline="\n")
        return results.Record(name.split("_", 1)[0], f"Study {name}", script, root=self.root, **arguments)

    def passing(self, name: str = "S01_first", **arguments) -> Path:
        """Write a record with one solver check and one met requirement."""
        record = self.record(name, **arguments)
        record.validate("closed form", value=1.0005, expected=1.0, tolerance=1e-3)
        requirement = {"S01": "REQ-AAA-001", "S02": "REQ-BBB-001"}[record.data["id"]]
        record.require(requirement, "the quantity", value=0.9, unit="kg", limit=1.0, comparison="<=")
        return record.write()

    def script(self, name: str, body: str) -> Path:
        path = self.folder(name) / "run.py"
        path.write_text(textwrap.dedent(body), encoding="utf-8", newline="\n")
        return path

    def run(self, script: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(script), *arguments],
            cwd=self.root, capture_output=True, text=True, timeout=120,
        )


@pytest.fixture
def tree(tmp_path) -> Tree:
    made = Tree(tmp_path / "tree")
    made.write_basis(BASIS)
    made.studies.mkdir(parents=True)
    for helper in ("vp.py", "collect.py"):
        shutil.copy(REPO / results.STUDIES / helper, made.studies / helper)
    made.write_owners(OWNERS)
    return made
