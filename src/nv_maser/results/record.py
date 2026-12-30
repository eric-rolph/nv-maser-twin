"""The record of one validation item: what a study checked and what it found.

A study folder ``studies/validation/<ITEM>_<slug>/`` holds a ``run.py`` that
builds a :class:`Record` and ends with :meth:`Record.write`. That writes
``results.json`` beside the script, in one form for every study, so that one
checker and one manifest serve all of them.

    rec = Record("S04", "Transmit and receive chain", __file__, package="vp-rfchain")
    rec.solver("ngspice", "42")
    rec.input("diode model", "1N4148", source="vendor SPICE model")
    rec.input_file(HERE / "tank.cir")
    rec.validate("RLC ring-down", value=tau, expected=2 * L / R, tolerance=1e-3)
    rec.require("REQ-RFC-012", "dead time at 10 mm", value=t, unit="s",
                limit=b["rf_dead_time_passive_s"][1], comparison="<=",
                key="rf_dead_time_passive_s")
    rec.predict("T-V6", "dead time at 10 mm", value=t, unit="s", tolerance=0.2)
    rec.write()

Schema version 1 keeps every field of the records written before the version
existed (``id``, ``title``, ``quick``, ``seed``, ``inputs``, ``validation``,
``requirements``, ``outputs``, ``figures``, ``notes``, ``status``,
``basis_sha256``, ``versions``, ``machine``, ``runtime_s``, ``command``) with
its meaning, and adds ``schema_version``, ``package``, ``solver``,
``compute``, ``input_hashes``, ``bench_predictions``, ``risks`` and
``change_requests``. A field is added, never renamed or dropped.
"""
from __future__ import annotations

import json
import math
import os
import platform
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from ..basis import _loader as _basis_loader
from ..basis import lf_sha256

SCHEMA_VERSION = 1
COMPARISONS = ("<=", ">=", "within", "info")
#: The folder of the validation studies, relative to the root of the source tree.
STUDIES = "studies/validation"
BASIS_RELATIVE_PATH = _basis_loader.SOURCE_RELATIVE_PATH
#: Environment variable that makes the studies read another issue of the design basis.
STUDY_BASIS_VARIABLE = "NV_MASER_STUDY_BASIS"
#: Folders of the source tree whose modules, once a study has imported them, are inputs of its result.
HASHED_FOLDERS = ("studies", "tests", "src")
#: What the record keeping itself loads in every study: infrastructure, not an input of any one of them.
_INFRASTRUCTURE_FILES = (f"{STUDIES}/vp.py", f"{STUDIES}/collect.py", "src/nv_maser/__init__.py")
_INFRASTRUCTURE_FOLDERS = ("src/nv_maser/basis/", "src/nv_maser/results/")
_T0 = time.time()


class ResultsError(RuntimeError):
    """A record, a study folder or the source tree is not what the tools need."""


def repo_root(start: str | os.PathLike[str] | None = None) -> Path:
    """The root of the source tree: the folder that holds the design basis.

    Searched upwards from *start* (a file or folder; default: the working
    directory, then this package).
    """
    starts = [Path(start).resolve()] if start is not None else [Path.cwd(), Path(__file__).resolve()]
    for origin in starts:
        for folder in (origin, *origin.parents):
            if (folder / BASIS_RELATIVE_PATH).is_file() and (folder / STUDIES).is_dir():
                return folder
    raise ResultsError(
        f"no source tree found above {starts[0]}: it holds {BASIS_RELATIVE_PATH} and {STUDIES}/"
    )


def basis_path(root: Path | None = None) -> Path:
    """The design basis that a study reads: the one in force, unless ``NV_MASER_STUDY_BASIS`` names another.

    A record belongs to the issue of the design basis it was computed for. After a new issue the
    variable names the frozen earlier one, so that a study can be run again as it was recorded
    and its record can be checked against that issue. A relative path starts at the root of the
    source tree.
    """
    root = root if root is not None else repo_root()
    other = os.environ.get(STUDY_BASIS_VARIABLE, "").strip()
    if not other:
        return root / BASIS_RELATIVE_PATH
    path = root / other  # an absolute path replaces the root
    if not path.is_file():
        raise ResultsError(f"{STUDY_BASIS_VARIABLE} names no file: {other}")
    return path


def basis(root: Path | None = None) -> dict[str, Any]:
    """The design basis as a plain dictionary: parameters by flat key, plus the
    tables ``requirements`` and ``validation``.

    Studies read their design numbers here. Package code uses the typed,
    read-only :mod:`nv_maser.basis` instead.
    """
    text = basis_path(root).read_text(encoding="utf-8")
    data = yaml.load(text, Loader=_basis_loader._YAML_LOADER)
    if not isinstance(data, dict):
        raise ResultsError(f"{BASIS_RELATIVE_PATH} is not a mapping")
    return data


def basis_sha256(root: Path | None = None) -> str:
    """Identity of the design basis: SHA-256 of the file with LF line endings."""
    return lf_sha256(basis_path(root).read_bytes())


def file_sha256(path: Path) -> str:
    """SHA-256 of a file with LF line endings, the same in every checkout."""
    return lf_sha256(path.read_bytes())


def is_infrastructure(relative_path: str) -> bool:
    """True for the modules every study loads through the record keeping.

    The helpers of the study folder, the loader of the design basis and this
    package are the same for every study; the design basis itself is in the
    record by its hash. Hashing them would make every record stale at once.
    """
    return relative_path in _INFRASTRUCTURE_FILES or relative_path.startswith(_INFRASTRUCTURE_FOLDERS)


def plain(x: Any) -> Any:
    """Numbers and containers of NumPy become plain Python, so that json can write them."""
    if hasattr(x, "tolist"):
        x = x.tolist()
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def validation_error(value: float, expected: float, relative: bool = True) -> tuple[float, bool]:
    """The error of a solver check and whether it is relative (never against zero)."""
    is_relative = bool(relative and expected != 0)
    error = abs(value - expected) / abs(expected) if is_relative else abs(value - expected)
    return error, is_relative


def judge(value: Any, limit: Any, comparison: str) -> bool | None:
    """The verdict of one requirement row; None when the row only informs."""
    if comparison not in COMPARISONS:
        raise ValueError(f"comparison must be one of {COMPARISONS}")
    if comparison == "info" or limit is None:
        return None
    if value is None:
        return False
    if comparison == "<=":
        return bool(value <= limit)
    if comparison == ">=":
        return bool(value >= limit)
    return bool(limit[0] <= value <= limit[1])


def status_of(validation: list[dict[str, Any]], requirements: list[dict[str, Any]]) -> str:
    if any(not row["passed"] for row in validation):
        return "solver not validated"
    if any(row["passed"] is False for row in requirements):
        return "requirement not met"
    return "pass"


class Record:
    """Collects what one study validated, what it found for each requirement, and writes results.json."""

    def __init__(
        self,
        item: str,
        title: str,
        script: str | os.PathLike[str],
        quick: bool = False,
        seed: int | None = None,
        *,
        package: str | None = None,
        root: Path | None = None,
    ) -> None:
        self.script = Path(script).resolve()
        self.folder = self.script.parent
        self.root = root if root is not None else repo_root(self.folder)
        self._input_files: dict[str, Path] = {}
        self._versions: dict[str, str] = {}
        self.data: dict[str, Any] = dict(
            schema_version=SCHEMA_VERSION, id=item, title=title, package=package, quick=bool(quick),
            seed=seed, solver=None, compute=None, inputs={}, input_hashes={}, validation=[],
            requirements=[], bench_predictions=[], risks=[], change_requests=[], outputs={},
            figures=[], notes=[],
        )

    # ── what went in ─────────────────────────────────────────────────────────
    def input(self, name: str, value: Any, source: str = "") -> None:
        """An input of the study and where it comes from (a basis key, a data sheet, a memo section)."""
        self.data["inputs"][name] = dict(value=plain(value), source=source)

    def input_file(self, path: str | os.PathLike[str]) -> None:
        """A file the result depends on. Its hash goes into the record; when the
        file changes, the record is stale and the study has to run again.

        The script itself and every module it imported from ``studies/``,
        ``tests/`` or ``src/`` of this source tree are added without being
        named. Name what the interpreter cannot see: data files, and the
        code of a program started as another process.
        """
        file = Path(path).resolve()
        if not file.is_file():
            raise ResultsError(f"input file not found: {path}")
        self._input_files[self._relative(file)] = file

    def solver(self, name: str, version: str = "") -> None:
        """The solver behind the numbers, with its version."""
        self.data["solver"] = dict(name=name, version=str(version))

    def version(self, name: str, version: Any) -> None:
        """The version of a library or program that ran in another process.

        What this process imported (numpy, scipy, magpylib, ...) is recorded
        without being named.
        """
        self._versions[name] = str(version)

    # ── what was checked and found ───────────────────────────────────────────
    def validate(self, name: str, value: float, expected: float, tolerance: float, reference: str = "",
                 relative: bool = True) -> bool:
        """A check of the solver against a closed form, a published case or an independent method."""
        err, is_relative = validation_error(value, expected, relative)
        ok = bool(err <= tolerance)
        self.data["validation"].append(dict(name=name, reference=reference, value=plain(value), expected=plain(expected),
                                            error=plain(err), tolerance=tolerance, relative=is_relative,
                                            passed=ok))
        return ok

    def require(self, req: str, quantity: str, value: Any, unit: str, limit: Any = None, comparison: str = "info",
                note: str = "", *, key: str | None = None) -> bool | None:
        """The study's result for one requirement of the design basis.

        comparison: '<=' or '>=' against limit; 'within' with limit = (low, high); 'info' records without judging.
        key: the parameter of the design basis the limit was taken from, when it is one.
        """
        ok = judge(value, limit, comparison)
        row = dict(id=req, quantity=quantity, value=plain(value), unit=unit, limit=plain(limit),
                   comparison=comparison, passed=ok, note=note)
        if key is not None:
            row["limit_key"] = key
        self.data["requirements"].append(row)
        return ok

    def predict(self, test: str, quantity: str, value: Any, unit: str, tolerance: Any = None, note: str = "") -> None:
        """What the model predicts for a bench test (T-V.., T-M..), to be compared with the measurement."""
        self.data["bench_predictions"].append(dict(test=test, quantity=quantity, value=plain(value), unit=unit,
                                                   tolerance=plain(tolerance), note=note))

    def risk(self, risk_id: str, status: str, note: str = "") -> None:
        """What the study says about a risk of the register (R1 ...): retired, reduced, open, raised."""
        self.data["risks"].append(dict(id=risk_id, status=status, note=note))

    def change_request(self, reference: str, summary: str = "") -> None:
        """A change request to the design basis that this study gave rise to (CR-<package>-<nn>)."""
        self.data["change_requests"].append(dict(id=reference, summary=summary))

    def output(self, name: str, value: Any) -> None:
        self.data["outputs"][name] = plain(value)

    def figure(self, name: str) -> None:
        self.data["figures"].append(name)

    def note(self, text: str) -> None:
        self.data["notes"].append(text)

    def status(self) -> str:
        return status_of(self.data["validation"], self.data["requirements"])

    # ── writing ──────────────────────────────────────────────────────────────
    def _relative(self, path: Path) -> str:
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            raise ResultsError(f"{path} is outside the source tree {self.root}") from None

    def _imported_modules(self) -> dict[str, Path]:
        """Modules loaded from studies/, tests/ or src/ of this tree: the code behind the result.

        A solver that was ported into the package is as much an input of a
        record as a library beside the study's script.
        """
        root = self.root.resolve()
        folders = [root / name for name in HASHED_FOLDERS]
        found: dict[str, Path] = {}
        for module in list(sys.modules.values()):
            name = getattr(module, "__file__", None)
            if not name or not str(name).endswith(".py"):
                continue
            file = Path(name).resolve()
            if not file.is_file() or not any(folder in file.parents for folder in folders):
                continue
            relative = file.relative_to(root).as_posix()
            if not is_infrastructure(relative):
                found[relative] = file
        return found

    def _compute_class(self) -> str | None:
        try:
            row = basis(self.root)["validation"].get(self.data["id"])
        except (OSError, KeyError, ResultsError):
            return None
        return row.get("compute") if isinstance(row, Mapping) else None

    def write(self, name: str = "results.json", machine: str | None = None) -> Path:
        versions = dict(python=platform.python_version())
        for mod in ("numpy", "scipy", "magpylib", "skfem", "qutip", "nv_maser"):
            if mod in sys.modules:
                versions[mod] = getattr(sys.modules[mod], "__version__", "?")
        versions.update(self._versions)
        files = {**self._imported_modules(), **self._input_files}
        if self.script.is_file():
            files[self._relative(self.script)] = self.script
        try:
            command = ("python " + Path(sys.argv[0]).resolve().relative_to(self.root).as_posix()
                       + "".join(" " + a for a in sys.argv[1:]))
        except ValueError:  # started by another program (a test runner, an interactive session)
            command = "python " + self._relative(self.script)
        self.data.update(status=self.status(), basis_sha256=basis_sha256(self.root), versions=versions,
                         machine=machine or ("colab" if os.environ.get("NVCLOUD") == "1" else "local"),
                         runtime_s=round(time.time() - _T0, 1),
                         command=command)
        self.data["compute"] = self._compute_class()
        self.data["input_hashes"] = {key: file_sha256(files[key]) for key in sorted(files)}
        path = self.folder / name
        path.write_text(json.dumps(self.data, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"{self.data['id']}: {self.data['status']}; {len(self.data['validation'])} validation checks, "
              f"{len(self.data['requirements'])} requirement results -> {self._relative(path)}")
        return path
