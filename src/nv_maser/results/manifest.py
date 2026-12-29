"""The manifest: every validation item and every requirement of the design basis in one roll-up.

The design basis says which items verify which requirement. The records say
what each simulation found. The manifest joins the two: one line per item
(pass, not met, stale, open with its owner package, or a bench test that
waits for hardware) and one line per requirement with every recorded value,
limit and verdict.

A requirement is ``pass`` only when every item the basis names for it has
evidence here. Nothing has been built, and the records of the other
repository cannot be read from this one, so a requirement that names a bench
test or a simulation recorded elsewhere reaches ``simulated: met`` at most,
and the manifest lists what it still waits for.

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
#: Verdicts of a requirement (besides ``not met``, ``waived`` and ``open``).
PASS = "pass"
SIMULATED = "simulated: met"
SIMULATED_IN_PART = "simulated: in part"
NOT_JUDGED = "recorded, not judged"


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

    Only a row of a simulation that the basis names for the requirement can
    judge it; a row of any other study is extra evidence (``named`` false)
    that closes nothing, though a failing one still counts against.

    * ``pass``: every item the basis names has a passing, counting result.
    * ``simulated: met``: every simulation of this repository that the basis
      names has one, but a bench test or a simulation recorded in the other
      repository is outstanding (``awaiting_bench``, ``awaiting_elsewhere``).
    * ``simulated: in part``: ``awaiting`` lists the simulations of this
      repository still to judge.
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
        for entry in found:
            entry["named"] = entry["item"] in requirement.verified_by
        counting = [entry for entry in found if entry["counts"]]
        failed = [entry for entry in counting if entry["passed"] is False]
        simulations = [i for i in requirement.verified_by if basis.validation[i].kind == "simulation"]
        bench = [i for i in requirement.verified_by if basis.validation[i].kind == "bench"]
        elsewhere = [
            i for i in simulations if _owner(owners, i, "simulation").get("repository", "twin") != "twin"
        ]
        judging = [entry for entry in counting if entry["named"] and entry["passed"] is not None]
        judged = {entry["item"] for entry in judging}
        awaiting = [i for i in simulations if i not in elsewhere and i not in judged]
        if any("waiver" not in entry for entry in failed):
            verdict = "not met"
        elif failed:
            verdict = "waived"
        elif any(entry["passed"] is True for entry in judging):
            if awaiting:
                verdict = SIMULATED_IN_PART
            else:
                verdict = SIMULATED if bench or elsewhere else PASS
        elif counting:
            verdict = NOT_JUDGED
        else:
            verdict = OPEN
        rows.append(
            dict(
                id=requirement.id, parameter=requirement.parameter, value=requirement.value,
                tolerance=requirement.tolerance, unit=requirement.unit,
                verified_by=list(requirement.verified_by),
                simulations=simulations, bench_tests=bench,
                verdict=verdict, awaiting=awaiting, awaiting_bench=list(bench),
                awaiting_elsewhere=elsewhere, results=found,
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
        requirements_awaiting_bench=sum(bool(row["awaiting_bench"]) for row in requirements),
        requirements_awaiting_elsewhere=sum(bool(row["awaiting_elsewhere"]) for row in requirements),
        results_from_unnamed_studies=sum(
            entry["counts"] and not entry["named"] for row in requirements for entry in row["results"]
        ),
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
    lines += [
        "", "## Requirements", "",
        "A requirement is `pass` only when every item the design basis names for it has evidence "
        "here. `simulated: met` means that the simulations of this repository meet it and that the "
        "items under \"awaiting\" are outstanding: a bench test waits for hardware, and a simulation "
        "marked (elsewhere) is recorded in the other repository.", "",
        "| id | parameter | verified by | verdict | awaiting | recorded results |", "|---|---|---|---|---|---|",
    ]
    for row in manifest["requirements"]:
        found = "; ".join(
            f"{r['item']}: {r['quantity']} = {r['value']} {r['unit']}"
            + (f" ({r['comparison']} {r['limit']})" if r["comparison"] != "info" else "")
            + ("" if r["counts"] else " [does not count]")
            + ("" if r["named"] else f" [extra: {r['item']} is not named for it]")
            for r in row["results"]
        )
        awaiting = ", ".join(
            row["awaiting"]
            + [f"{item} (bench)" for item in row["awaiting_bench"]]
            + [f"{item} (elsewhere)" for item in row["awaiting_elsewhere"]]
        )
        lines.append(
            f"| {row['id']} | {row['parameter']} | {', '.join(row['verified_by'])} | {row['verdict']} | "
            f"{awaiting} | {found} |"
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
    lines.append(
        f"  {summary['requirements_awaiting_bench']} requirement(s) name a bench test and "
        f"{summary['requirements_awaiting_elsewhere']} a simulation recorded in another repository: "
        "those are 'simulated: met' at most, never 'pass'"
    )
    if summary["results_from_unnamed_studies"]:
        lines.append(
            f"  {summary['results_from_unnamed_studies']} result(s) come from a study the basis does not "
            "name for the requirement: extra evidence, it closes nothing"
        )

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
    "BENCH", "BLOCKING", "ELSEWHERE", "MANIFEST_FILE", "NOT_JUDGED", "OPEN", "OWNERS_FILE", "PASS",
    "Problem", "SIMULATED", "SIMULATED_IN_PART", "TABLE_FILE", "build", "dumps", "read_owners", "table", "verify", "write",
]
