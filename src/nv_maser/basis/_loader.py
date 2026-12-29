"""Loader of the design basis.

``design_basis.yaml`` is written by the basis generator in
``studies/design_basis/_chief/`` and stored at
``docs/design-basis/design_basis.yaml``. The package carries a copy next to
this module so that an installed package (a wheel, the container image) has
the numbers without a source tree; ``python -m nv_maser.basis sync`` renews
the copy and a test fails while the two differ.

Nothing here knows a count or a value of the file: the loader returns what
the file holds, and :func:`check` asks the file whether it is consistent with
itself.
"""
from __future__ import annotations

import copy
import difflib
import functools
import hashlib
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

#: The copy that the package reads.
PACKAGE_COPY = Path(__file__).with_name("design_basis.yaml")
#: Where the generated file lives in a source tree, relative to its root.
SOURCE_RELATIVE_PATH = "docs/design-basis/design_basis.yaml"
#: Layouts of the file this loader understands (the key ``schema_version``).
SUPPORTED_SCHEMA_VERSIONS = (1,)
#: The two tables at the end of the file; every other top-level key is a parameter.
TABLES = ("requirements", "validation")
#: A stand-in file of the hardware repository marks itself with this key.
PLACEHOLDER_KEY = "placeholder"
COMPUTE_CLASSES = ("local-light", "local-queue", "colab", "bench")

REQUIREMENT_ID = re.compile(r"REQ-[A-Z]{3}-\d{3}")
SIMULATION_ID = re.compile(r"S\d{2}")
BENCH_ID = re.compile(r"T-[VM]\d{1,2}")
_REQUIREMENT_FIELDS = ("parameter", "value", "tolerance", "unit", "basis", "verified_by", "keys")
_VALIDATION_FIELDS = ("what", "method", "compute", "proves")

# libyaml reads the file about ten times faster and gives the same values.
_YAML_LOADER: Any = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

Scalar = bool | int | float | str
Value = Scalar | tuple[Scalar, ...]


class BasisError(KeyError):
    """The design basis has no such entry, or the entry cannot answer the question."""

    def __str__(self) -> str:  # KeyError would show the message in quotes
        return str(self.args[0]) if self.args else ""


def _closest(name: str, known: Iterator[str] | Mapping[str, Any]) -> str:
    close = difflib.get_close_matches(name, list(known), n=3)
    return f"; did you mean {', '.join(close)}?" if close else ""


@dataclass(frozen=True)
class Requirement:
    """One row of the requirement tables (section 6 of DESIGN_BASIS.md)."""

    id: str
    parameter: str
    value: str
    """The required value as the document states it (text, with its units)."""
    tolerance: str
    unit: str
    basis: str
    """The evidence the requirement rests on."""
    verified_by: tuple[str, ...]
    keys: tuple[str, ...]
    """The parameter keys that carry this requirement's numbers; may be empty."""
    limits: Mapping[str, Value] = field(default_factory=dict)
    """Typed value of every key in :attr:`keys`. Empty when the requirement names none."""

    @property
    def has_typed_limits(self) -> bool:
        return bool(self.limits)

    def limit(self, key: str | None = None) -> Value:
        """The typed value of *key*, or of the only key when *key* is omitted.

        A requirement that names no parameter key has its limit only as text
        (:attr:`value` and :attr:`tolerance`). That is said here instead of
        guessing a number out of the sentence.
        """
        if not self.limits:
            raise BasisError(
                f"{self.id} names no parameter key: its limit exists only as text "
                f"(value {self.value!r}, tolerance {self.tolerance!r}). Ask for a key with "
                "a change request; do not type the number into code"
            )
        if key is None:
            if len(self.limits) > 1:
                raise BasisError(
                    f"{self.id} names {len(self.limits)} keys, say which: {', '.join(self.limits)}"
                )
            return next(iter(self.limits.values()))
        if key not in self.limits:
            raise BasisError(
                f"{self.id} does not name the key {key!r} (it names: {', '.join(self.limits)})"
            )
        return self.limits[key]


@dataclass(frozen=True)
class ValidationItem:
    """One row of the validation plan (section 11 of DESIGN_BASIS.md)."""

    id: str
    what: str
    method: str
    compute: str
    proves: tuple[str, ...]

    @property
    def kind(self) -> str:
        """``"simulation"`` for S01, S02, ...; ``"bench"`` for T-V1, T-M0, ..."""
        return "simulation" if SIMULATION_ID.fullmatch(self.id) else "bench"


def _freeze(value: Any) -> Any:
    return tuple(_freeze(item) for item in value) if isinstance(value, list) else value


def _thaw(value: Any) -> Any:
    return [_thaw(item) for item in value] if isinstance(value, tuple) else value


def lf_sha256(data: bytes) -> str:
    """SHA-256 of *data* with LF line endings: the same for every checkout."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


class Basis(Mapping[str, Value]):
    """The design basis: a read-only mapping of its parameters, plus the two tables.

    ``basis["plate_cube_edge_m"]`` is a number in SI units (the last part of a
    key names the unit); a list in the file is a tuple here. ``requirements``
    and ``validation`` are keyed by identifier, in the order of the file.
    """

    def __init__(self, data: Mapping[str, Any], *, sha256: str, path: Path | None = None) -> None:
        if not isinstance(data, Mapping) or not data:
            raise BasisError(f"{path or 'the design basis'}: expected a non-empty mapping")
        for table in TABLES:
            if not isinstance(data.get(table), Mapping):
                raise BasisError(f"{path or 'the design basis'}: the table {table!r} is missing")
        self._parameters: Mapping[str, Value] = MappingProxyType(
            {key: _freeze(value) for key, value in data.items() if key not in TABLES}
        )
        requirements = {}
        for identifier, row in data["requirements"].items():
            row = row if isinstance(row, Mapping) else {}
            keys = tuple(row.get("keys") or ())
            requirements[identifier] = Requirement(
                id=identifier,
                parameter=str(row.get("parameter", "")),
                value=str(row.get("value", "")),
                tolerance=str(row.get("tolerance", "")),
                unit=str(row.get("unit", "")),
                basis=str(row.get("basis", "")),
                verified_by=tuple(row.get("verified_by") or ()),
                keys=keys,
                limits=MappingProxyType(
                    {key: self._parameters[key] for key in keys if key in self._parameters}
                ),
            )
        self.requirements: Mapping[str, Requirement] = MappingProxyType(requirements)
        items = {}
        for identifier, row in data["validation"].items():
            row = row if isinstance(row, Mapping) else {}
            items[identifier] = ValidationItem(
                id=identifier,
                what=str(row.get("what", "")),
                method=str(row.get("method", "")),
                compute=str(row.get("compute", "")),
                proves=tuple(row.get("proves") or ()),
            )
        self.validation: Mapping[str, ValidationItem] = MappingProxyType(items)
        self.sha256 = sha256
        self.path = path
        self._raw: Mapping[str, Any] = data

    # ── the parameters ───────────────────────────────────────────────────────
    def __getitem__(self, key: str) -> Value:
        try:
            return self._parameters[key]
        except KeyError:
            hint = _closest(key, self._parameters)
            if key in TABLES:
                hint = f"; the table is the attribute .{key}"
            raise BasisError(f"the design basis has no parameter {key!r}{hint}") from None

    def __iter__(self) -> Iterator[str]:
        return iter(self._parameters)

    def __len__(self) -> int:
        return len(self._parameters)

    def __repr__(self) -> str:
        return (
            f"<Basis {self.basis_id}: {len(self)} parameters, {len(self.requirements)} "
            f"requirements, {len(self.validation)} validation items, sha256 {self.sha256[:12]}>"
        )

    @property
    def parameters(self) -> Mapping[str, Value]:
        return self._parameters

    @property
    def basis_id(self) -> str:
        return str(self._parameters.get("basis_id", ""))

    def default(self, key: str) -> Any:
        """The value of *key* as a configuration default: a new list for a list."""
        return _thaw(self[key])

    # ── the tables ───────────────────────────────────────────────────────────
    def requirement(self, identifier: str) -> Requirement:
        try:
            return self.requirements[identifier]
        except KeyError:
            raise BasisError(
                f"the design basis has no requirement {identifier!r}"
                f"{_closest(identifier, self.requirements)}"
            ) from None

    def validation_item(self, identifier: str) -> ValidationItem:
        try:
            return self.validation[identifier]
        except KeyError:
            raise BasisError(
                f"the design basis has no validation item {identifier!r}"
                f"{_closest(identifier, self.validation)}"
            ) from None

    def requirements_naming(self, key: str) -> tuple[str, ...]:
        """The requirements whose numbers the parameter *key* carries."""
        return tuple(r.id for r in self.requirements.values() if key in r.keys)

    def as_dict(self) -> dict[str, Any]:
        """A plain copy, as ``yaml.safe_load`` gives it (lists, nested tables)."""
        return copy.deepcopy(dict(self._raw))


def read(path: Path) -> Basis:
    """Read the design basis at *path* (not cached)."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise BasisError(f"cannot read the design basis {path}: {exc}") from exc
    try:
        data = yaml.load(raw.decode("utf-8"), Loader=_YAML_LOADER)
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise BasisError(f"{path} is not valid UTF-8 YAML: {exc}") from exc
    return Basis(data, sha256=lf_sha256(raw), path=path)


@functools.lru_cache(maxsize=8)
def _cached(path: Path, modified_ns: int, size: int) -> Basis:
    return read(path)


def load(path: str | Path | None = None) -> Basis:
    """The design basis; the package copy unless *path* names another file.

    The result is cached until the file changes.
    """
    file = Path(path) if path is not None else PACKAGE_COPY
    try:
        stat = file.stat()
    except OSError as exc:
        raise BasisError(f"cannot read the design basis {file}: {exc}") from exc
    return _cached(file, stat.st_mtime_ns, stat.st_size)


def source_copy() -> Path | None:
    """The generated file of the source tree this package runs from, if there is one."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / SOURCE_RELATIVE_PATH
        if candidate.is_file() and (parent / "pyproject.toml").is_file():
            return candidate
    return None


def sync(source: Path | None = None, destination: Path | None = None) -> bool:
    """Copy the generated file over the package copy; True when bytes changed.

    The copy is written with LF line endings whatever the checkout holds.
    """
    source = source if source is not None else source_copy()
    if source is None:
        raise BasisError(
            f"no source tree found: {SOURCE_RELATIVE_PATH} is not above this package. "
            "Pass the file to copy"
        )
    destination = destination if destination is not None else PACKAGE_COPY
    wanted = source.read_bytes().replace(b"\r\n", b"\n")
    if destination.is_file() and destination.read_bytes() == wanted:
        return False
    destination.write_bytes(wanted)
    return True


# ── the file's own consistency ───────────────────────────────────────────────


def _is_flat(value: Any) -> bool:
    scalar = (bool, int, float, str)
    if isinstance(value, scalar):
        return True
    return isinstance(value, tuple) and all(isinstance(item, scalar) for item in value)


def check(path: str | Path | None = None, *, source: Path | None = None) -> list[str]:
    """Everything that is wrong with the design basis at *path*; empty when sound.

    The rules are those of the consistency check of the basis generator that
    need nothing but the file, plus the rules the hardware repository applies
    when it vendors the file (LF line endings, no key ``placeholder``).

    The package copy (no *path*) must also be the generated file of this
    source tree, when there is one. Another file is compared with a file
    only when *source* names it: a candidate basis is not a stale copy.
    """
    file = Path(path) if path is not None else PACKAGE_COPY
    try:
        raw = file.read_bytes()
        basis = read(file)
    except BasisError as exc:
        return [str(exc)]
    problems: list[str] = []
    if b"\r\n" in raw:
        problems.append(f"{file.name}: CRLF line endings (the file is stored with LF)")
    if PLACEHOLDER_KEY in basis:
        problems.append(f"the key {PLACEHOLDER_KEY!r} marks a stand-in file, not a design basis")
    version = basis.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        problems.append(
            f"schema_version {version!r}: this loader reads {list(SUPPORTED_SCHEMA_VERSIONS)}"
        )
    if not basis.basis_id:
        problems.append("basis_id is missing")
    nested = [key for key, value in basis.items() if not _is_flat(value)]
    if nested:
        problems.append(f"parameters must be scalars or flat lists: {nested}")

    raw_tables = basis.as_dict()
    for identifier, requirement in basis.requirements.items():
        if not REQUIREMENT_ID.fullmatch(identifier):
            problems.append(f"{identifier}: not a requirement identifier (REQ-XXX-nnn)")
        row = raw_tables["requirements"][identifier]
        if not isinstance(row, dict) or sorted(row) != sorted(_REQUIREMENT_FIELDS):
            problems.append(f"{identifier}: expected the fields {', '.join(_REQUIREMENT_FIELDS)}")
            continue
        if not (requirement.parameter and requirement.value and requirement.basis):
            problems.append(f"{identifier}: parameter, value and basis must not be empty")
        if not requirement.verified_by:
            problems.append(f"{identifier}: names no validation item")
        for named in requirement.verified_by:
            if named not in basis.validation:
                problems.append(f"{identifier}: verified by {named}, which is not a validation item")
            elif identifier not in basis.validation[named].proves:
                problems.append(f"{identifier}: verified by {named}, but {named} does not prove it")
        for key in requirement.keys:
            if key not in basis:
                problems.append(f"{identifier}: names the key {key!r}, which is not a parameter")
    for identifier, item in basis.validation.items():
        simulation = bool(SIMULATION_ID.fullmatch(identifier))
        if not simulation and not BENCH_ID.fullmatch(identifier):
            problems.append(f"{identifier}: not a validation identifier (Snn, T-Vn or T-Mn)")
        row = raw_tables["validation"][identifier]
        if not isinstance(row, dict) or sorted(row) != sorted(_VALIDATION_FIELDS):
            problems.append(f"{identifier}: expected the fields {', '.join(_VALIDATION_FIELDS)}")
            continue
        if item.compute not in COMPUTE_CLASSES:
            problems.append(f"{identifier}: compute class {item.compute!r} is not one of the four")
        elif (item.compute == "bench") == simulation:
            problems.append(f"{identifier}: compute class {item.compute!r} does not fit its kind")
        if not item.proves:
            problems.append(f"{identifier}: proves no requirement")
        for requirement_id in item.proves:
            if requirement_id not in basis.requirements:
                problems.append(f"{identifier}: proves {requirement_id}, which is not a requirement")
            elif identifier not in basis.requirements[requirement_id].verified_by:
                problems.append(
                    f"{identifier}: proves {requirement_id}, which does not name {identifier}"
                )

    is_package_copy = path is None
    if source is None and is_package_copy:
        source = source_copy()
    if source is not None and source.resolve() != file.resolve():
        try:
            same = lf_sha256(source.read_bytes()) == basis.sha256
        except OSError as exc:
            problems.append(f"cannot read {source}: {exc}")
        else:
            if not same and is_package_copy:
                problems.append(
                    f"{file.name} in the package differs from {SOURCE_RELATIVE_PATH}; "
                    "run `python -m nv_maser.basis sync`"
                )
            elif not same:
                problems.append(f"{file.name} differs from {source.name}")
    return problems
