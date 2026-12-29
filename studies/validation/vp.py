"""Shared helpers of the validation studies (the simulations S01 to S26 of the design basis).

Every study folder ``studies/validation/Sxx_<name>/`` holds a ``run.py`` that ends with
``Record.write()``.  That writes ``results.json`` in one common form, so that ``collect.py`` can
build one manifest of everything that has been simulated, with a pass or fail per requirement.

    from vp import Record, basis                      # after sys.path.insert(0, <studies/validation>)
    b = basis()                                       # design_basis.yaml as a dict (flat keys, SI units)
    rec = Record("S04", "Transmit and receive chain", __file__)
    rec.validate("RLC ring-down time constant", value=tau, expected=2 * L / R, tolerance=1e-3)
    rec.require("REQ-RFC-012", "dead time at 10 mm", value=t_dead, unit="s", limit=199e-6, comparison="<=")
    rec.output("coil_current_peak_A", 25.8)
    rec.write()

Design numbers come from ``basis()``; a study never carries its own copy of one.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASIS_PATH = ROOT / "docs" / "design-basis" / "design_basis.yaml"
COMPARISONS = ("<=", ">=", "within", "info")
_T0 = time.time()


def basis() -> dict:
    """The design basis as a dictionary: parameters by flat key, plus 'requirements' and 'validation'."""
    import yaml

    return yaml.safe_load(BASIS_PATH.read_text(encoding="utf-8"))


def basis_sha256() -> str:
    """Identity of the design basis: SHA-256 of the file with LF line endings, whatever the checkout holds."""
    return hashlib.sha256(BASIS_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _plain(x):
    """Numbers and containers of NumPy become plain Python, so that json can write them."""
    if hasattr(x, "tolist"):
        x = x.tolist()
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


class Record:
    """Collects what one study validated, what it found for each requirement, and writes results.json."""

    def __init__(self, item: str, title: str, script: str, quick: bool = False, seed: int | None = None):
        self.folder = Path(script).resolve().parent
        self.data = dict(id=item, title=title, quick=bool(quick), seed=seed, inputs={}, validation=[], requirements=[],
                         outputs={}, figures=[], notes=[])

    def input(self, name: str, value, source: str = "") -> None:
        """An input of the study and where it comes from (a basis key, a data sheet, a memo section)."""
        self.data["inputs"][name] = dict(value=_plain(value), source=source)

    def validate(self, name: str, value: float, expected: float, tolerance: float, reference: str = "",
                 relative: bool = True) -> bool:
        """A check of the solver against a closed form, a published case or an independent method."""
        err = abs(value - expected) / abs(expected) if relative and expected != 0 else abs(value - expected)
        ok = bool(err <= tolerance)
        self.data["validation"].append(dict(name=name, reference=reference, value=_plain(value), expected=_plain(expected),
                                            error=_plain(err), tolerance=tolerance, relative=bool(relative and expected != 0),
                                            passed=ok))
        return ok

    def require(self, req: str, quantity: str, value, unit: str, limit=None, comparison: str = "info", note: str = "") -> bool | None:
        """The study's result for one requirement of the design basis.

        comparison: '<=' or '>=' against limit; 'within' with limit = (low, high); 'info' records without judging.
        """
        if comparison not in COMPARISONS:
            raise ValueError(f"comparison must be one of {COMPARISONS}")
        if comparison == "info" or limit is None:
            ok = None
        elif comparison == "<=":
            ok = bool(value <= limit)
        elif comparison == ">=":
            ok = bool(value >= limit)
        else:
            ok = bool(limit[0] <= value <= limit[1])
        self.data["requirements"].append(dict(id=req, quantity=quantity, value=_plain(value), unit=unit, limit=_plain(limit),
                                              comparison=comparison, passed=ok, note=note))
        return ok

    def output(self, name: str, value) -> None:
        self.data["outputs"][name] = _plain(value)

    def figure(self, name: str) -> None:
        self.data["figures"].append(name)

    def note(self, text: str) -> None:
        self.data["notes"].append(text)

    def status(self) -> str:
        if any(not v["passed"] for v in self.data["validation"]):
            return "solver not validated"
        if any(r["passed"] is False for r in self.data["requirements"]):
            return "requirement not met"
        return "pass"

    def write(self, name: str = "results.json", machine: str | None = None) -> Path:
        import os

        versions = dict(python=platform.python_version())
        for mod in ("numpy", "scipy", "magpylib", "skfem", "qutip"):
            if mod in sys.modules:
                versions[mod] = getattr(sys.modules[mod], "__version__", "?")
        self.data.update(status=self.status(), basis_sha256=basis_sha256(), versions=versions,
                         machine=machine or ("colab" if os.environ.get("NVCLOUD") == "1" else "local"),
                         runtime_s=round(time.time() - _T0, 1),
                         command="python " + Path(sys.argv[0]).resolve().relative_to(ROOT).as_posix() + "".join(" " + a for a in sys.argv[1:]))
        path = self.folder / name
        path.write_text(json.dumps(self.data, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"{self.data['id']}: {self.data['status']}; {len(self.data['validation'])} validation checks, "
              f"{len(self.data['requirements'])} requirement results -> {path.relative_to(ROOT).as_posix()}")
        return path
