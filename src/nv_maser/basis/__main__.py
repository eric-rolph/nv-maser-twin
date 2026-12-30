"""``python -m nv_maser.basis show | check | sync``."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import _loader
from ._loader import Basis, BasisError


def _counts(basis: Basis) -> str:
    kinds = [item.kind for item in basis.validation.values()]
    return (
        f"{len(basis)} parameters, {len(basis.requirements)} requirements, "
        f"{len(basis.validation)} validation items "
        f"({kinds.count('simulation')} simulations, {kinds.count('bench')} bench tests)"
    )


def _show(basis: Basis, name: str | None, as_json: bool) -> int:
    if name is None:
        summary = {
            "basis_id": basis.basis_id,
            "basis_date": basis.get("basis_date"),
            "basis_status": basis.get("basis_status"),
            "sha256": basis.sha256,
            "parameters": len(basis),
            "requirements": len(basis.requirements),
            "validation_items": len(basis.validation),
        }
        if as_json:
            print(json.dumps(summary, indent=1))
        else:
            print(f"{basis.basis_id} ({basis.get('basis_date')}): {basis.get('basis_status')}")
            print(_counts(basis))
            print(f"sha256 {basis.sha256}")
        return 0
    entry: dict[str, object]
    if name in basis.requirements:
        requirement = basis.requirement(name)
        entry = {
            "id": requirement.id,
            "parameter": requirement.parameter,
            "value": requirement.value,
            "tolerance": requirement.tolerance,
            "unit": requirement.unit,
            "basis": requirement.basis,
            "verified_by": list(requirement.verified_by),
            "limits": {key: basis.default(key) for key in requirement.limits},
        }
    elif name in basis.validation:
        item = basis.validation_item(name)
        entry = {
            "id": item.id,
            "kind": item.kind,
            "what": item.what,
            "method": item.method,
            "compute": item.compute,
            "proves": list(item.proves),
        }
    else:
        entry = {
            "key": name,
            "value": basis.default(name),  # raises BasisError with the close names
            "requirements": list(basis.requirements_naming(name)),
        }
    if as_json:
        print(json.dumps(entry, indent=1))
    else:
        for label, content in entry.items():
            print(f"{label}: {content}")
    return 0


def _check(path: Path | None) -> int:
    problems = _loader.check(path)
    if problems:
        print(f"{len(problems)} problem(s) in the design basis:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    basis = _loader.load(path)
    print(f"{basis.basis_id}: {_counts(basis)}")
    print(f"no key named {_loader.PLACEHOLDER_KEY!r}; requirements and validation items name each other")
    source = _loader.source_copy()
    if path is None and source is not None:
        print(f"package copy and {_loader.SOURCE_RELATIVE_PATH}: one SHA-256, {basis.sha256}")
    else:
        print(f"sha256 {basis.sha256}")
    return 0


def _sync(source: Path | None, only_check: bool) -> int:
    source = source if source is not None else _loader.source_copy()
    if source is None:
        print(f"no source tree found ({_loader.SOURCE_RELATIVE_PATH}); pass --from FILE")
        return 1
    in_step = (
        _loader.PACKAGE_COPY.is_file()
        and _loader.lf_sha256(source.read_bytes())
        == _loader.lf_sha256(_loader.PACKAGE_COPY.read_bytes())
    )
    if only_check:
        print("the package copy is in step" if in_step else "the package copy is out of step")
        return 0 if in_step else 1
    changed = _loader.sync(source)
    print("package copy renewed" if changed else "the package copy is already in step")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nv_maser.basis",
        description="The design basis as the twin reads it.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("show", help="a summary, or one key, requirement or item")
    show.add_argument("name", nargs="?", help="parameter key, REQ-XXX-nnn, Snn, T-Vn or T-Mn")
    show.add_argument("--json", action="store_true", help="print JSON")
    check = commands.add_parser("check", help="exit 1 unless the file is sound")
    check.add_argument("--file", type=Path, help="check this file instead of the package copy")
    sync = commands.add_parser("sync", help="renew the package copy from the source tree")
    sync.add_argument("--from", dest="source", type=Path, help="the generated file to copy")
    sync.add_argument("--check", action="store_true", help="only say whether a copy is needed")
    args = parser.parse_args(argv)
    try:
        if args.command == "show":
            return _show(_loader.load(), args.name, args.json)
        if args.command == "check":
            return _check(args.file)
        return _sync(args.source, args.check)
    except BasisError as exc:
        print(f"nv_maser.basis: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
