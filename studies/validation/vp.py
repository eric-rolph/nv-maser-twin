"""Shared helpers of the validation studies (the simulations S01 to S26 of the design basis).

Every study folder ``studies/validation/Sxx_<name>/`` holds a ``run.py`` that ends with
``Record.write()``.  That writes ``results.json`` in one common form, so that one checker and one
manifest serve every study (``python -m nv_maser.results check | build | verify``).

    from vp import Record, basis                      # after sys.path.insert(0, <studies/validation>)
    b = basis()                                       # design_basis.yaml as a dict (flat keys, SI units)
    rec = Record("S04", "Transmit and receive chain", __file__)
    rec.validate("RLC ring-down time constant", value=tau, expected=2 * L / R, tolerance=1e-3)
    rec.require("REQ-RFC-012", "dead time at 10 mm", value=t_dead, unit="s", limit=199e-6, comparison="<=")
    rec.output("coil_current_peak_A", 25.8)
    rec.write()

Design numbers come from ``basis()``; a study never carries its own copy of one.

This file is a thin shim: the record, its schema and its checker live in the package, in
``nv_maser.results``.  The names and call signatures here are those the first studies were written
against (``Record`` with input, validate, require, output, figure, note, write; ``basis``;
``basis_sha256``; ``ROOT``; ``BASIS_PATH``), so those studies run unchanged.  ``Record`` has gained
``solver``, ``input_file``, ``predict``, ``risk`` and ``change_request``, and the keywords
``package=`` (constructor) and ``key=`` (require); see studies/validation/README.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The package of this source tree, also where it is not installed (a study started with a bare
# interpreter, or a worktree whose environment holds another checkout).
if "nv_maser" not in sys.modules and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nv_maser import results as _results  # noqa: E402
from nv_maser.results.record import basis_path as _basis_path  # noqa: E402

# The issue in force, or the one that NV_MASER_STUDY_BASIS names.
BASIS_PATH = _basis_path(ROOT)

COMPARISONS = _results.COMPARISONS


def basis() -> dict:
    """The design basis as a dictionary: parameters by flat key, plus 'requirements' and 'validation'."""
    return _results.basis(ROOT)


def chief_results(check: str) -> dict:
    """The stored results of a chief check, such as 'c1_baseline_head', for the issue that the study reads.

    A frozen issue keeps the results of its own checks beside it (``c1_results.json``).
    """
    frozen = BASIS_PATH.with_name(f"{check.partition('_')[0]}_results.json")
    path = frozen if frozen.is_file() else ROOT / "studies" / "design_basis" / "_chief" / check / "results.json"
    return json.loads(path.read_text(encoding="utf-8"))


def basis_sha256() -> str:
    """Identity of the design basis: SHA-256 of the file with LF line endings, whatever the checkout holds."""
    return _results.basis_sha256(ROOT)


class Record(_results.Record):
    """Collects what one study validated, what it found for each requirement, and writes results.json."""

    def __init__(self, item: str, title: str, script: str, quick: bool = False, seed: int | None = None,
                 *, package: str | None = None):
        super().__init__(item, title, script, quick=quick, seed=seed, package=package, root=ROOT)
