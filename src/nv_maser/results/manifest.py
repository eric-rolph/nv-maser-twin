"""The manifest: every validation item and every requirement of the design basis in one roll-up.

The design basis says which items verify which requirement. The records say
what each simulation found. The manifest joins the two: one line per item
(pass, not met, stale, open with its owner package, or a bench test that
waits for hardware) and one line per requirement with every recorded value,
limit and verdict.

It is built on demand and is deterministic: no date, no machine name. The
files ``MANIFEST.json`` and ``RESULTS.md`` are written on the integration
branch only, never on the branch of one study, so that branches do not
collide in them.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from ..basis import Basis
from .checker import BLOCKING, Problem, Study, check, load_basis, studies_folder
from .record import SCHEMA_VERSION, STUDIES, ResultsError

OWNERS_FILE = "owners.yaml"
MANIFEST_FILE = "MANIFEST.json"
TABLE_FILE = "RESULTS.md"
#: Item verdicts of an item without a usable record.
OPEN = "open"
BENCH = "bench test"
ELSEWHERE = "recorded elsewhere"


def read_owners(root: Path) -> dict[str, dict[str, str]]:
    """Which package delivers which item: ``studies/validation/owners.yaml``."""
    path = studies_folder(root) / OWNERS_FILE
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError:
        return {}
    except yaml.YAMLError as exc:
        raise ResultsError(f"{STUDIES}/{OWNERS_FILE} is not valid YAML: {exc}") from exc
    items = (data or {}).get("items", {})
    if not isinstance(items, dict) or not all(isinstance(row, dict) for row in items.values()):
        raise ResultsError(f"{STUDIES}/{OWNERS_FILE}: 'items' must map item identifiers to rows")
    return {str(item): {str(k): str(v) for k, v in row.items()} for item, row in items.items()}


def _owner(owners: dict[str, dict[str, str]], item: str, kind: str) -> dict[str, str]:
    """The row of *item*, else the default of its kind (``bench`` or ``simulation``)."""
    return owners.get(item) or owners.get(f"default-{kind}") or {}


def _item_rows(basis: Basis, studies: list[Study], owners: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    by_item = {study.item: study for study in studies if study.data}
    broken = {Path(study.path).parent.name.split("_", 1)[0]: study for study in studies if not study.data}
    rows = []
    for item in basis.validation.values():
        owner = _owner(owners, item.id, item.kind)
        row: dict[str, Any] = dict(
            id=item.id, kind=item.kind, what=item.what, compute=item.compute,
            owner=owner.get("owner"), proves=list(item.proves),
        )
        study = by_item.get(item.id) or broken.get(item.id)
        if study is not None:
            requirements = study.data.get("requirements", [])
            row.update(
                status=study.verdict,
                path=study.path,
                package=study.data.get("package"),
                quick=bool(study.data.get("quick", False)),
                solver_checks=len(study.data.get("validation", [])),
                results=len(requirements),
                met=sum(r["passed"] is True for r in requirements),
                not_met=sum(r["passed"] is False for r in requirements),
                waived=sum(r["passed"] is False and r["id"] in study.waivers for r in requirements),
                problems=[problem.text for problem in study.problems],
            )
        elif item.kind == "bench":
            row.update(status=BENCH)
        elif owner.get("repository", "twin") != "twin":
            row.update(status=ELSEWHERE, repository=owner["repository"])
        else:
            row.update(status=OPEN)
        rows.append(row)
    return rows


def _requirement_rows(
    basis: Basis, studies: list[Study], owners: dict[str, dict[str, str]]
) -> list[dict[str, Any]]:
    """One row per requirement.

    ``pass`` needs a passing, counting result from every simulation of this
    repository that the basis names for the requirement; with fewer it is
    ``partly proven`` and ``awaiting`` lists the simulations still to judge.
    """
    results: dict[str, list[dict[str, Any]]] = {}
    for study in studies:
        for result in study.data.get("requirements", []):
            waived = result["passed"] is False and result["id"] in study.waivers
            entry = dict(
                item=study.item, quantity=result["quantity"], value=result["value"],
                unit=result["unit"], limit=result["limit"], comparison=result["comparison"],
                passed=result["passed"], counts=study.counts,
            )
            if result.get("limit_key"):
                entry["limit_key"] = result["limit_key"]
            if waived:
                entry["waiver"] = study.waivers[result["id"]]
            results.setdefault(result["id"], []).append(entry)
    rows = []
    for requirement in basis.requirements.values():
        found = results.get(requirement.id, [])
        counting = [entry for entry in found if entry["counts"]]
        failed = [entry for entry in counting if entry["passed"] is False]
        simulations = [i for i in requirement.verified_by if basis.validation[i].kind == "simulation"]
        elsewhere = [
            i for i in simulations if _owner(owners, i, "simulation").get("repository", "twin") != "twin"
        ]
        judged = {entry["item"] for entry in counting if entry["passed"] is not None}
        awaiting = [i for i in simulations if i not in elsewhere and i not in judged]
        if any("waiver" not in entry for entry in failed):
            verdict = "not met"
        elif failed:
            verdict = "waived"
        elif any(entry["passed"] is True for entry in counting):
            verdict = "partly proven" if awaiting else "pass"
        elif counting:
            verdict = "recorded, not judged"
        else:
            verdict = OPEN
        rows.append(
            dict(
                id=requirement.id, parameter=requirement.parameter, value=requirement.value,
                tolerance=requirement.tolerance, unit=requirement.unit,
                verified_by=list(requirement.verified_by),
                simulations=simulations,
                bench_tests=[i for i in requirement.verified_by if basis.validation[i].kind == "bench"],
                verdict=verdict, awaiting=awaiting, recorded_elsewhere=elsewhere, results=found,
            )
        )
    return rows


def build(root: Path, only: set[str] | None = None) -> dict[str, Any]:
    """The manifest of the source tree at *root* as a dictionary."""
    basis = load_basis(root)
    studies, problems = check(root, only)
    owners = read_owners(root)
    items = _item_rows(basis, studies, owners)
    requirements = _requirement_rows(basis, studies, owners)
    usable = [study for study in studies if study.data]
    simulations = [row for row in items if row["kind"] == "simulation"]
    verdicts = sorted({row["verdict"] for row in requirements})
    summary = dict(
        simulations=len(simulations),
        bench_tests=len(items) - len(simulations),
        requirements=len(requirements),
        requirements_naming_an_item=sum(bool(row["verified_by"]) for row in requirements),
        simulations_with_a_record=sum("path" in row for row in simulations),
        simulations_passing=sum(row["status"] in ("pass", "pass with waivers") for row in simulations),
        items_without_owner=[row["id"] for row in items if not row["owner"]],
        requirements_by_verdict={
            verdict: sum(row["verdict"] == verdict for row in requirements) for verdict in verdicts
        },
    )
    return dict(
        schema_version=SCHEMA_VERSION,
        basis_id=basis.basis_id,
        basis_sha256=basis.sha256,
        summary=summary,
        items=items,
        requirements=requirements,
        # The four fields below are those of the first manifest (collect.py).
        studies=[
            {
                "id": study.item, "title": study.data["title"], "status": study.data["status"],
                "quick": study.data["quick"], "path": study.path,
                "requirements": study.data["requirements"], "validation": study.data["validation"],
            }
            for study in usable
        ],
        simulations_without_results=sorted(row["id"] for row in simulations if "path" not in row),
        requirements_with_a_result=sorted({r["id"] for s in usable for r in s.data["requirements"]}),
        problems=[str(problem) for problem in problems],
    )


def dumps(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest, indent=1) + "\n"


def table(manifest: dict[str, Any]) -> str:
    """RESULTS.md: the manifest as a page to read."""
    summary = manifest["summary"]
    items = manifest["items"]
    lines = [
        "# Validation studies: results", "",
        "Generated by `python -m nv_maser.results build --write`; do not edit. Every number is "
        "from a model; nothing has been built or measured.", "",
        f"Design basis {manifest['basis_id']} (SHA-256 `{manifest['basis_sha256']}`).", "",
        f"{summary['simulations_with_a_record']} of {summary['simulations']} simulations of the design "
        f"basis have results; {len(manifest['requirements_with_a_result'])} of {summary['requirements']} "
        "requirements have at least one simulated result. "
        f"{summary['bench_tests']} bench tests wait for hardware.", "",
        "## Simulations", "",
        "| id | what | owner | status | solver checks | requirement results | met | not met | results |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in items:
        if row["kind"] != "simulation":
            continue
        if "path" in row:
            lines.append(
                f"| {row['id']} | {row['what']} | {row['package'] or row['owner'] or '-'} | {row['status']} | "
                f"{row['solver_checks']} | {row['results']} | {row['met']} | {row['not_met']} | `{row['path']}` |"
            )
        else:
            lines.append(f"| {row['id']} | {row['what']} | {row['owner'] or '-'} | {row['status']} | | | | | |")
    lines += ["", "## Requirements", "", "| id | parameter | verified by | verdict | recorded results |", "|---|---|---|---|---|"]
    for row in manifest["requirements"]:
        found = "; ".join(
            f"{r['item']}: {r['quantity']} = {r['value']} {r['unit']}"
            + (f" ({r['comparison']} {r['limit']})" if r["comparison"] != "info" else "")
            + ("" if r["counts"] else " [does not count]")
            for r in row["results"]
        )
        lines.append(
            f"| {row['id']} | {row['parameter']} | {', '.join(row['verified_by'])} | {row['verdict']} | {found} |"
        )
    if manifest["problems"]:
        lines += ["", "## Open problems", ""] + [f"- {problem}" for problem in manifest["problems"]]
    return "\n".join(lines) + "\n"


def write(root: Path, manifest: dict[str, Any]) -> list[Path]:
    folder = studies_folder(root)
    written = []
    for name, text in ((MANIFEST_FILE, dumps(manifest)), (TABLE_FILE, table(manifest))):
        path = folder / name
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)
    return written


def verify(root: Path) -> tuple[list[str], list[str]]:
    """What the manifest shows, and what is wrong with it.

    Wrong is: a requirement that names no validation item, an item nobody
    owns, any open problem of a record, and a stored ``MANIFEST.json`` that
    is not the one this tree builds. An item without a record is not wrong;
    it is reported as open with its owner.
    """
    manifest = build(root)
    summary = manifest["summary"]
    lines = [
        f"design basis {manifest['basis_id']}, sha256 {manifest['basis_sha256']}",
        f"{summary['simulations']} simulation and {summary['bench_tests']} bench items listed",
        f"{summary['requirements_naming_an_item']} of {summary['requirements']} requirements name "
        "at least one item",
    ]
    for row in manifest["items"]:
        if row["kind"] != "simulation":
            continue
        owner = row.get("package") or row["owner"] or "nobody"
        detail = f"{row['results']} requirement results, {row['met']} met, {row['not_met']} not met" if "path" in row else ""
        where = f" in the {row['repository']} repository" if row.get("repository") else ""
        lines.append(f"  {row['id']:4s} {row['status'] + where:34s} owner {owner:22s} {detail}".rstrip())
    bench = [row for row in manifest["items"] if row["kind"] == "bench"]
    bench_owners = sorted({row["owner"] or "nobody" for row in bench})
    lines.append(
        f"  {len(bench)} bench tests ({bench[0]['id']} to {bench[-1]['id']}) wait for hardware; "
        f"procedures by {', '.join(bench_owners)}" if bench else "  no bench tests"
    )
    verdicts = ", ".join(f"{count} {verdict}" for verdict, count in summary["requirements_by_verdict"].items())
    lines.append(f"requirements: {verdicts}")

    wrong = list(manifest["problems"])
    if summary["requirements_naming_an_item"] != summary["requirements"]:
        unnamed = [row["id"] for row in manifest["requirements"] if not row["verified_by"]]
        wrong.append(f"requirements that name no validation item: {unnamed}")
    if summary["items_without_owner"]:
        wrong.append(
            f"items without an owner in {STUDIES}/{OWNERS_FILE}: {summary['items_without_owner']}"
        )
    stored = studies_folder(root) / MANIFEST_FILE
    if stored.is_file() and stored.read_text(encoding="utf-8") != dumps(manifest):
        wrong.append(
            f"{STUDIES}/{MANIFEST_FILE} is not what this tree builds; "
            "run `python -m nv_maser.results build --write`"
        )
    return lines, wrong


__all__ = [
    "BENCH", "BLOCKING", "ELSEWHERE", "MANIFEST_FILE", "OPEN", "OWNERS_FILE", "Problem", "TABLE_FILE",
    "build", "dumps", "read_owners", "table", "verify", "write",
]
