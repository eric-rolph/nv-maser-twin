"""The checker of the validation records.

A record counts only when it is well formed, was computed for the design
basis and the input files as they are now, is a full run, its solver checks
passed, its verdicts follow from its own numbers, a limit that names a key
of the basis is the value of that key, and every requirement it does not
meet has a reason in the study's ``waivers.json``. Anything else is
an open problem, and :func:`check` lists them all.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..basis import Basis
from ..basis import _loader as _basis_loader
from .record import (
    COMPARISONS,
    SCHEMA_VERSION,
    STUDIES,
    ResultsError,
    basis_path,
    file_sha256,
    judge,
    status_of,
    validation_error,
)

#: The fields every record has had since the first study.
REQUIRED_FIELDS = (
    "id", "title", "status", "quick", "validation", "requirements", "outputs",
    "basis_sha256", "versions", "runtime_s", "command",
)
#: The fields schema version 1 adds, with the value an older record is read with.
ADDED_FIELDS: Mapping[str, Any] = {
    "schema_version": 0, "package": None, "solver": None, "compute": None, "input_hashes": {},
    "bench_predictions": [], "risks": [], "change_requests": [], "inputs": {}, "figures": [],
    "notes": [], "seed": None, "machine": None,
}
_VALIDATION_ROW = ("name", "value", "expected", "error", "tolerance", "passed")
_REQUIREMENT_ROW = ("id", "quantity", "value", "unit", "limit", "comparison", "passed")

# Kinds of problem. A record with one of the first group proves nothing.
MALFORMED = "malformed"
#: An input file of the record (its script, a module it imported, a named file) changed or is gone.
STALE = "stale"
#: The record was computed for another issue of the design basis.
STALE_BASIS = "stale basis"
QUICK = "quick run"
SOLVER = "solver check"
INCONSISTENT = "inconsistent"
NOT_MET = "requirement not met"
UNKNOWN = "unknown identifier"
MISSING = "no record"
BLOCKING = (MALFORMED, STALE, STALE_BASIS, QUICK, SOLVER, INCONSISTENT)
#: Verdict of a sound record whose requirement rows only inform: it proves nothing yet.
NOTHING_JUDGED = "recorded, nothing judged"


@dataclass(frozen=True)
class Problem:
    kind: str
    where: str
    text: str

    def __str__(self) -> str:
        return f"{self.where}: {self.text}"


@dataclass
class Study:
    """One record as the checker read it."""

    item: str
    path: str
    """Path of results.json relative to the root of the source tree."""
    data: dict[str, Any]
    waivers: dict[str, str] = field(default_factory=dict)
    problems: list[Problem] = field(default_factory=list)

    @property
    def counts(self) -> bool:
        """True when the rows of this record may stand as results."""
        return not any(problem.kind in BLOCKING for problem in self.problems)

    @property
    def verdict(self) -> str:
        """One word for the manifest."""
        kinds = {problem.kind for problem in self.problems}
        for kind in (MALFORMED, STALE, STALE_BASIS, SOLVER, INCONSISTENT, QUICK, UNKNOWN, NOT_MET):
            if kind in kinds:
                words = {SOLVER: "solver not validated", QUICK: "quick run only", STALE_BASIS: STALE}
                return words.get(kind, kind)
        verdicts = [row["passed"] for row in self.data["requirements"]]
        if any(verdict is False for verdict in verdicts):
            return "pass with waivers"
        if not any(verdict is True for verdict in verdicts):
            return NOTHING_JUDGED
        return "pass"


def studies_folder(root: Path) -> Path:
    return root / STUDIES


def record_paths(root: Path) -> list[Path]:
    """Every results.json of a study folder, in the order of the item names."""
    return sorted(studies_folder(root).glob("S*/results.json"))


def item_of_folder(folder: Path) -> str:
    """``S04`` for ``S04_txrx_chain``."""
    return folder.name.split("_", 1)[0]


def find_runner(root: Path, item: str) -> Path:
    """The ``run.py`` of *item*; exactly one study folder may claim an item."""
    found = sorted(studies_folder(root).glob(f"{item}_*/run.py"))
    if len(found) != 1:
        what = "no study folder" if not found else f"{len(found)} study folders"
        raise ResultsError(f"{item}: {what} named {STUDIES}/{item}_<name>/ with a run.py")
    return found[0]


def _same_basis_hashes(root: Path) -> set[str]:
    """The hash of the design basis, and the hash its bytes have with CRLF endings.

    A record written in a CRLF checkout by the first version of the helper
    carries the second; it is the same design basis.
    """
    data = basis_path(root).read_bytes().replace(b"\r\n", b"\n")
    return {
        hashlib.sha256(data).hexdigest(),
        hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest(),
    }


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _shape_problems(data: Any) -> list[str]:
    if not isinstance(data, dict):
        return ["not a JSON object"]
    missing = [key for key in REQUIRED_FIELDS if key not in data]
    if missing:
        return [f"missing {missing}"]
    problems = []
    version = data.get("schema_version", 0)
    if not isinstance(version, int) or version > SCHEMA_VERSION:
        problems.append(
            f"schema_version {version!r}: this checker reads versions up to {SCHEMA_VERSION}"
        )
    for name, wanted in (("validation", _VALIDATION_ROW), ("requirements", _REQUIREMENT_ROW)):
        rows = data[name]
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            problems.append(f"'{name}' must be a list of rows")
            continue
        for number, row in enumerate(rows, 1):
            lacking = [key for key in wanted if key not in row]
            if lacking:
                problems.append(f"{name} row {number} lacks {lacking}")
    if not isinstance(data.get("input_hashes", {}), dict):
        problems.append("'input_hashes' must map paths to hashes")
    return problems


def _consistency_problems(data: dict[str, Any]) -> list[str]:
    """Verdicts that do not follow from the numbers beside them."""
    problems = []
    for row in data["validation"]:
        value, expected, tolerance = row["value"], row["expected"], row["tolerance"]
        if not all(_is_number(x) for x in (value, expected, tolerance)):
            if row["passed"]:
                problems.append(f"solver check '{row['name']}' passed without numbers")
            continue
        error, _ = validation_error(value, expected, bool(row.get("relative", True)))
        if bool(error <= tolerance) != bool(row["passed"]):
            problems.append(
                f"solver check '{row['name']}': recorded as {'passed' if row['passed'] else 'failed'}, "
                f"but its error is {error:.3g} against a tolerance of {tolerance:.3g}"
            )
    for row in data["requirements"]:
        comparison = row["comparison"]
        if comparison not in COMPARISONS:
            problems.append(f"{row['id']}: unknown comparison {comparison!r}")
            continue
        try:
            verdict = judge(row["value"], row["limit"], comparison)
        except (TypeError, IndexError, KeyError):
            problems.append(f"{row['id']}: value {row['value']!r} cannot be compared with {row['limit']!r}")
            continue
        if verdict != row["passed"]:
            problems.append(
                f"{row['id']}: recorded as passed = {row['passed']}, but {row['value']} "
                f"{comparison} {row['limit']} gives {verdict}"
            )
    if all(isinstance(row.get("passed"), bool) for row in data["validation"]):
        expected_status = status_of(data["validation"], data["requirements"])
        if data["status"] != expected_status:
            problems.append(f"status is {data['status']!r}, the rows give {expected_status!r}")
    return problems


def _limit_problem(row: dict[str, Any], basis: Basis) -> str | None:
    """A limit that names a key of the basis must be the value of that key.

    Compared for ``<=`` and ``>=`` rows with one number as the limit: it is
    the value of the key, or one entry of it when the key holds a list. A
    ``within`` range is built around a key and is not compared.
    """
    key, limit = row.get("limit_key"), row["limit"]
    if key is None or key not in basis or row["comparison"] not in ("<=", ">=") or not _is_number(limit):
        return None
    value = basis[key]
    entries = list(value) if isinstance(value, tuple) else [value]
    numbers = [entry for entry in entries if isinstance(entry, (int, float)) and not isinstance(entry, bool)]
    if len(numbers) != len(entries):
        return None
    if any(math.isclose(limit, number, rel_tol=1e-9, abs_tol=0.0) for number in numbers):
        return None
    return f"{row['id']}: the limit {limit} is said to be {key}, which is {value} in the design basis"


def _read_waivers(folder: Path) -> tuple[dict[str, str], str | None]:
    path = folder / "waivers.json"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}, None
    try:
        waivers = json.loads(text)
    except ValueError as exc:
        return {}, f"waivers.json is not JSON ({exc})"
    if not isinstance(waivers, dict) or not all(
        isinstance(reason, str) and reason.strip() for reason in waivers.values()
    ):
        return {}, "waivers.json must map requirement identifiers to reasons"
    return {str(key): reason for key, reason in waivers.items()}, None


def read_study(path: Path, root: Path, basis: Basis, same_basis: set[str] | None = None) -> Study:
    """Read one results.json and list everything that is wrong with it."""
    relative = path.relative_to(root).as_posix()
    item = item_of_folder(path.parent)
    study = Study(item=item, path=relative, data={})

    def problem(kind: str, text: str) -> None:
        study.problems.append(Problem(kind, relative, text))

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        problem(MALFORMED, f"not JSON ({exc})")
        return study
    shape = _shape_problems(data)
    if shape:
        for text in shape:
            problem(MALFORMED, text)
        return study
    study.data = {**{key: default for key, default in ADDED_FIELDS.items()}, **data}
    study.item = str(data["id"])
    if study.item != item:
        problem(MALFORMED, f"the record says {study.item}, its folder says {item}")
    waivers, waiver_error = _read_waivers(path.parent)
    study.waivers = waivers
    if waiver_error:
        problem(MALFORMED, waiver_error)

    planned = basis.validation.get(study.item)
    if planned is None or planned.kind != "simulation":
        problem(UNKNOWN, f"{study.item} is not a simulation of the design basis")
    current_basis = data["basis_sha256"] in (same_basis or _same_basis_hashes(root))
    if not current_basis:
        problem(STALE_BASIS, "computed for another version of design_basis.yaml; run it again")
    for name, recorded in sorted(study.data["input_hashes"].items()):
        file = root / name
        if not file.is_file():
            problem(STALE, f"input {name} no longer exists; run it again")
        elif file_sha256(file) != recorded:
            problem(STALE, f"input {name} changed since the run; run it again")
    if data["quick"]:
        problem(QUICK, "only a quick run is recorded")
    for row in data["validation"]:
        if not row["passed"]:
            error, tolerance = row["error"], row["tolerance"]
            detail = (
                f" (error {error:.3g}, tolerance {tolerance:.3g})"
                if _is_number(error) and _is_number(tolerance) else ""
            )
            problem(SOLVER, f"solver check failed: {row['name']}{detail}")
    for text in _consistency_problems(data):
        problem(INCONSISTENT, text)
    for row in data["requirements"]:
        if row["id"] not in basis.requirements:
            problem(UNKNOWN, f"unknown requirement {row['id']}")
            continue
        key = row.get("limit_key")
        if key is not None and key not in basis:
            problem(UNKNOWN, f"{row['id']}: the limit names the key {key!r}, which is not a parameter")
        # The limits of a record for another issue of the basis are those of that issue.
        wrong_limit = _limit_problem(row, basis) if current_basis else None
        if wrong_limit:
            problem(INCONSISTENT, wrong_limit)
        if row["passed"] is False and row["id"] not in waivers:
            problem(
                NOT_MET,
                f"{row['id']} not met: {row['quantity']} = {row['value']} {row['unit']} "
                f"(limit {row['comparison']} {row['limit']})",
            )
    for row in study.data["bench_predictions"]:
        test = str(row.get("test")) if isinstance(row, dict) else ""
        if test not in basis.validation or basis.validation[test].kind != "bench":
            problem(UNKNOWN, f"prediction for {test!r}, which is not a bench test of the design basis")
    return study


def load_basis(root: Path) -> Basis:
    """The design basis of the source tree at *root* (not the package copy)."""
    return _basis_loader.load(basis_path(root))


def check(root: Path, only: Iterable[str] | None = None) -> tuple[list[Study], list[Problem]]:
    """Read every record (or those of the items in *only*) and list the open problems."""
    basis = load_basis(root)
    same_basis = _same_basis_hashes(root)
    wanted = set(only) if only is not None else None
    studies = []
    for path in record_paths(root):
        if wanted is not None and item_of_folder(path.parent) not in wanted:
            continue
        studies.append(read_study(path, root, basis, same_basis))
    problems = [problem for study in studies for problem in study.problems]
    seen: dict[str, str] = {}
    for study in studies:
        if study.item in seen and study.data:
            problems.append(Problem(MALFORMED, study.path, f"{study.item} also has a record in {seen[study.item]}"))
        seen.setdefault(study.item, study.path)
    if wanted is not None:
        for item in sorted(wanted - {item_of_folder(Path(study.path).parent) for study in studies}):
            problems.append(Problem(MISSING, item, "no results.json"))
    return studies, problems
