"""``python -m nv_maser.basis``: show, check and sync."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest
import yaml

from nv_maser import basis
from nv_maser.basis import _loader
from nv_maser.basis.__main__ import main


def test_check_reports_the_counts_of_the_file_and_one_hash(capsys):
    assert main(["check"]) == 0
    out = capsys.readouterr().out
    loaded = basis.load()
    kinds = [item.kind for item in loaded.validation.values()]
    assert (
        f"{len(loaded)} parameters, {len(loaded.requirements)} requirements, "
        f"{len(loaded.validation)} validation items "
        f"({kinds.count('simulation')} simulations, {kinds.count('bench')} bench tests)"
    ) in out
    assert "no key named 'placeholder'" in out
    assert f"one SHA-256, {loaded.sha256}" in out


def test_check_exits_1_and_lists_the_problems(tmp_path, capsys):
    data = basis.load().as_dict()
    data["placeholder"] = True
    data["requirements"][next(iter(data["requirements"]))]["verified_by"] = ["S99"]
    path = tmp_path / "design_basis.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8", newline="\n")
    assert main(["check", "--file", str(path)]) == 1
    out = capsys.readouterr().out
    assert "problem(s) in the design basis" in out
    assert "placeholder" in out and "S99" in out


def test_check_of_another_sound_file_prints_its_hash(tmp_path, capsys):
    path = tmp_path / "design_basis.yaml"
    path.write_bytes(basis.PACKAGE_COPY.read_bytes())
    assert main(["check", "--file", str(path)]) == 0
    assert f"sha256 {basis.sha256()}" in capsys.readouterr().out


def test_check_of_a_sound_candidate_file_does_not_call_it_a_stale_copy(tmp_path, capsys):
    path = tmp_path / "other_basis.yaml"
    path.write_bytes(basis.PACKAGE_COPY.read_bytes() + b"candidate_extra_key_m: 1.1\n")
    assert main(["check", "--file", str(path)]) == 0
    out = capsys.readouterr().out
    assert f"sha256 {basis.lf_sha256(path.read_bytes())}" in out
    assert "differs" not in out and "sync" not in out and "one SHA-256" not in out


def test_show_without_a_name_is_the_summary(capsys):
    assert main(["show"]) == 0
    out = capsys.readouterr().out
    assert basis.basis_id() in out and basis.sha256() in out
    assert main(["show", "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["sha256"] == basis.sha256()
    assert summary["parameters"] == len(basis.load())
    assert summary["requirements"] == len(basis.load().requirements)
    assert summary["validation_items"] == len(basis.load().validation)


def test_show_a_key_a_requirement_and_an_item(capsys):
    loaded = basis.load()
    requirement = next(r for r in loaded.requirements.values() if r.keys)
    key = requirement.keys[0]
    assert main(["show", key, "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["value"] == loaded.default(key)
    assert requirement.id in shown["requirements"]

    assert main(["show", requirement.id, "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["limits"] == {k: loaded.default(k) for k in requirement.keys}
    assert shown["verified_by"] == list(requirement.verified_by)

    item = next(iter(loaded.validation.values()))
    assert main(["show", item.id]) == 0
    out = capsys.readouterr().out
    assert f"id: {item.id}" in out and f"kind: {item.kind}" in out and item.what in out


def test_show_an_unknown_name_exits_1_with_the_close_names(capsys):
    key = next(iter(basis.load()))
    assert main(["show", key + "x"]) == 1
    assert f"did you mean {key}" in capsys.readouterr().out


def test_sync_check_says_that_the_copies_are_in_step(capsys):
    assert main(["sync", "--check"]) == 0
    assert "in step" in capsys.readouterr().out
    assert main(["sync"]) == 0
    assert "already in step" in capsys.readouterr().out


def test_sync_check_notices_a_copy_that_is_out_of_step(tmp_path, capsys):
    other = tmp_path / "generated.yaml"
    other.write_bytes(basis.PACKAGE_COPY.read_bytes() + b"extra_key: 1\n")
    assert main(["sync", "--check", "--from", str(other)]) == 1
    assert "out of step" in capsys.readouterr().out


def test_sync_renews_the_package_copy(tmp_path, monkeypatch, capsys):
    copy = tmp_path / "design_basis.yaml"
    monkeypatch.setattr(_loader, "PACKAGE_COPY", copy)
    assert main(["sync"]) == 0
    assert "renewed" in capsys.readouterr().out
    assert copy.read_bytes() == basis.PACKAGE_COPY.read_bytes()


def test_sync_without_a_source_tree_exits_1(monkeypatch, capsys):
    monkeypatch.setattr(_loader, "source_copy", lambda: None)
    assert main(["sync"]) == 1
    assert "pass --from FILE" in capsys.readouterr().out


def test_the_makefile_targets_run_the_commands_the_guide_shows():
    """`make basis-check` and the three beside it are plain commands, like every recipe."""
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "Makefile").read_text(encoding="utf-8")
    for target, command in {
        "basis-check": "python -m nv_maser.basis check",
        "basis-sync": "python -m nv_maser.basis sync",
        "validation-check": "python -m nv_maser.results check",
        "validation-verify": "python -m nv_maser.results verify",
    }.items():
        assert f"\n{target}:" in text and f"\n\t{command}\n" in text, target
        assert target in text.split(".PHONY:")[1].split("\n\n")[0], f"{target} is not declared phony"


def test_a_command_is_required():
    with pytest.raises(SystemExit) as stop:
        main([])
    assert stop.value.code == 2


def test_the_module_runs_as_a_program():
    """The call the contributing guide and the acceptance checks show."""
    done = subprocess.run(
        [sys.executable, "-m", "nv_maser.basis", "check"],
        capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert basis.sha256() in done.stdout
