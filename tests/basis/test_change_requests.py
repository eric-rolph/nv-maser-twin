"""Change requests to the design basis: the form CONTRIBUTING.md describes, checked.

A package that finds a number of the basis wrong writes
``docs/design-basis/change-requests/CR-<package>-<nn>.yaml`` and carries on
with the value of the basis. The steward applies accepted requests in the
generator. This test holds every such file, and the example in the guide, to
one form.
"""
from __future__ import annotations

import copy
import re
from pathlib import Path

import pytest
import yaml

from .._repo_files import repo_files

REPO = Path(__file__).resolve().parents[2]
FOLDER = "docs/design-basis/change-requests"
FIELDS = {
    "id", "package", "date", "basis_id", "basis_sha256", "status", "summary", "changes",
    "evidence", "affected_requirements", "decision",
}
STATES = ("proposed", "accepted", "rejected", "applied")
_NAME = re.compile(r"CR-([a-z0-9]+(?:-[a-z0-9]+)*)-(\d{2})")


def problems(name: str, request: object) -> list[str]:
    """What is wrong with the change request in the file *name* (without folder)."""
    stem = name.removesuffix(".yaml")
    match = _NAME.fullmatch(stem)
    if not name.endswith(".yaml") or not match:
        return [f"{name}: name the file CR-<package>-<nn>.yaml"]
    if not isinstance(request, dict):
        return [f"{name}: not a mapping"]
    found = []
    if set(request) != FIELDS:
        missing, extra = sorted(FIELDS - set(request)), sorted(set(request) - FIELDS)
        found.append(f"{name}: fields missing {missing}, unknown {extra}")
        return found
    if request["id"] != stem:
        found.append(f"{name}: id {request['id']!r} is not the file name")
    if request["package"] != match.group(1):
        found.append(f"{name}: package {request['package']!r} is not the one in the file name")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(request["date"])):
        found.append(f"{name}: date must be YYYY-MM-DD")
    if request["status"] not in STATES:
        found.append(f"{name}: status must be one of {', '.join(STATES)}")
    if request["status"] in ("accepted", "rejected", "applied") and not str(request["decision"]).strip():
        found.append(f"{name}: a decided request carries the steward's note in 'decision'")
    for field in ("basis_id", "basis_sha256", "summary"):
        if not str(request[field] or "").strip():
            found.append(f"{name}: {field} is empty")
    changes = request["changes"]
    if not isinstance(changes, list) or not changes:
        found.append(f"{name}: 'changes' lists at least one change")
        changes = []
    for number, change in enumerate(changes, 1):
        if not isinstance(change, dict):
            found.append(f"{name}: change {number} is not a mapping")
            continue
        target = {"key", "requirement"} & set(change)
        if len(target) != 1:
            found.append(f"{name}: change {number} names a key or a requirement, one of the two")
        if "requirement" in change and "field" not in change:
            found.append(f"{name}: change {number} says which field of the requirement changes")
        lacking = [field for field in ("old", "new", "reason") if field not in change]
        if lacking:
            found.append(f"{name}: change {number} lacks {lacking}")
        elif not str(change["reason"]).strip():
            found.append(f"{name}: change {number} gives no reason")
    if not isinstance(request["evidence"], list) or not request["evidence"]:
        found.append(f"{name}: 'evidence' names at least one record, script or source")
    requirements = request["affected_requirements"]
    if not isinstance(requirements, list) or not all(
        re.fullmatch(r"REQ-[A-Z]{3}-\d{3}", str(item)) for item in requirements
    ):
        found.append(f"{name}: 'affected_requirements' is a list of REQ-XXX-nnn")
    return found


@pytest.fixture(scope="module")
def example() -> dict:
    """The example of the contributing guide: the form is defined in one place."""
    text = (REPO / "CONTRIBUTING.md").read_text(encoding="utf-8")
    block = re.search(r"```yaml\n(id: CR-.*?)```", text, flags=re.S)
    assert block, "CONTRIBUTING.md shows a change request"
    return yaml.safe_load(block.group(1))


def test_the_example_in_the_guide_has_the_form(example):
    assert problems(f"{example['id']}.yaml", example) == []
    assert set(example) == FIELDS


def test_every_change_request_in_the_repository_has_the_form():
    found = []
    for name in repo_files(REPO, ".yaml", ".yml", ".md", ".json"):
        if not name.startswith(FOLDER + "/"):
            continue
        file = name.rsplit("/", 1)[1]
        if file == "README.md":
            continue
        try:
            request = yaml.safe_load((REPO / name).read_text(encoding="utf-8"))
        except yaml.YAMLError as error:
            found.append(f"{file}: not YAML ({error})")
            continue
        found += problems(file, request)
    assert not found, "\n".join(found)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.update(id="CR-other-01"), "is not the file name"),
        (lambda r: r.update(package="someone"), "is not the one in the file name"),
        (lambda r: r.update(date="29.12.2026"), "date must be YYYY-MM-DD"),
        (lambda r: r.update(status="done"), "status must be one of"),
        (lambda r: r.update(status="accepted"), "carries the steward's note"),
        (lambda r: r.update(basis_sha256=""), "basis_sha256 is empty"),
        (lambda r: r.update(changes=[]), "lists at least one change"),
        (lambda r: r["changes"][0].update(requirement="REQ-RFC-012"), "a key or a requirement, one of the two"),
        (lambda r: r["changes"][0].pop("new"), "lacks ['new']"),
        (lambda r: r["changes"][0].update(reason=" "), "gives no reason"),
        (lambda r: r.update(changes=["text"]), "change 1 is not a mapping"),
        (lambda r: r.update(evidence=[]), "names at least one record"),
        (lambda r: r.update(affected_requirements=["RFC-012"]), "is a list of REQ-XXX-nnn"),
        (lambda r: r.pop("decision"), "fields missing ['decision']"),
        (lambda r: r.update(note="x"), "unknown ['note']"),
    ],
)
def test_a_request_that_breaks_the_form_is_reported(example, change, message):
    request = copy.deepcopy(example)
    change(request)
    found = problems(f"{example['id']}.yaml", request)
    assert any(message in text for text in found), found


def test_a_change_of_a_requirement_names_its_field(example):
    request = copy.deepcopy(example)
    request["changes"] = [{"requirement": "REQ-RFC-012", "old": "199 us", "new": "214 us", "reason": "r"}]
    assert any("which field" in text for text in problems(f"{example['id']}.yaml", request))
    request["changes"][0]["field"] = "value"
    assert problems(f"{example['id']}.yaml", request) == []


@pytest.mark.parametrize("name", ["request.yaml", "CR-vp-rfchain-1.yaml", "CR-vp_rfchain-01.yaml", "CR-vp-rfchain-01.yml"])
def test_the_file_name_is_part_of_the_form(example, name):
    assert problems(name, example) == [f"{name}: name the file CR-<package>-<nn>.yaml"]


def test_a_file_that_is_no_mapping(example):
    assert problems("CR-vp-rfchain-01.yaml", ["a"]) == ["CR-vp-rfchain-01.yaml: not a mapping"]


def test_the_example_in_the_guide_cannot_be_taken_for_a_filed_request(example):
    """It named a real package, a real key and real requirements with numbers that were
    not those of the basis."""
    from nv_maser import basis

    loaded = basis.load()
    text = (REPO / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "The example below is made up" in text
    assert example["package"] == "example"
    assert all(change.get("key") not in loaded for change in example["changes"])
    assert not set(example["affected_requirements"]) & set(loaded.requirements)
    assert not (REPO / example["evidence"][0]).exists()
