"""The legacy registry is complete, well formed and strict in both directions.

What the rules are and how a package closes an entry is written in the
README of this folder. The tests below are the rules.
"""
from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest
import yaml

from . import registry
from .registry import Entry, RegistryError, parse_entry

REPO = registry.REPO


@pytest.fixture(scope="module")
def entries() -> list[Entry]:
    return registry.load()


# ── The rules on this repository ──────────────────────────────────────────────


def test_every_entry_file_is_well_formed(entries: list[Entry]) -> None:
    """Loading parses every file strictly; here: nothing else hides in the folders.

    An empty registry is not refused here: it is right when no legacy module
    and no legacy section is left, and the next test says so otherwise.
    """
    strays = [
        path.relative_to(registry.HERE).as_posix()
        for folder in ("modules", "sections", "defects")
        for path in (registry.HERE / folder).rglob("*")
        if path.is_file() and path.suffix != ".yaml"
    ]
    assert not strays, f"only entry files belong here: {strays}"
    assert all("\n" not in e.note and e.note for e in entries)
    broken = [e.path for e in entries if re.search(r"\btwin-(\s|$)", e.note)]
    assert not broken, f"a package key is wrapped across two lines of the note: {broken}"
    longest = max(len(f"tests/known_legacy/{e.path}") for e in entries)
    assert longest <= 95, f"entry path of {longest} characters; the tree had 95 at most"


def test_every_legacy_module_and_section_has_exactly_one_entry(entries: list[Entry]) -> None:
    """A module or section without an entry fails; an entry without target fails."""
    problems = registry.target_problems(
        entries, registry.legacy_modules(), registry.config_sections()
    )
    assert not problems, "\n".join(problems)


def test_the_package_keys_are_the_twin_packages_of_the_plan_in_force() -> None:
    """The keys and waves of the registry are the headings of section 6 of the plan, revision 2."""
    in_the_plan = registry.plan_packages()

    assert registry.WAVES == in_the_plan, "registry.WAVES and the plan list different packages or waves"
    assert len(registry.PACKAGES) == len(set(registry.PACKAGES)) == len(in_the_plan) > 16
    assert all(re.fullmatch(r"[a-z]+(-[a-z]+)+", key) for key in registry.PACKAGES)
    assert not set(registry.FIRST_PLAN_ONLY) & set(registry.PACKAGES)
    assert "(twin repository, wave 2)" in registry.PLAN.read_text(encoding="utf-8")


def test_every_entry_names_a_package_and_the_wave_of_this_plan(entries: list[Entry]) -> None:
    """100 % of the entries; no key of the first plan is left, in a key or in a note."""
    assert entries, "premise: the registry is not empty yet"
    wrong = [e.path for e in entries if e.package not in registry.WAVES or e.wave != registry.WAVES[e.package]]
    assert not wrong, wrong
    assert len({e.package for e in entries}) >= 2, "premise: the entries are spread over packages"
    named = {
        e.path: sorted(set(re.findall(r"\btwin-[a-z]+(?:-[a-z]+)*", e.note)) - set(registry.WAVES))
        for e in entries
    }
    stale = {path: keys for path, keys in named.items() if keys}
    assert not stale, f"notes that name a package the plan does not have: {stale}"


def test_the_entries_are_where_the_plan_puts_them(entries: list[Entry]) -> None:
    """repoint.py has nothing left to do: every owner key follows table 10.1 of the plan."""
    from . import repoint

    owners = registry.plan_dispositions()
    for entry in entries:
        assert entry.package == repoint.wanted_package(entry.kind, entry.target, owners), entry.path
    assert repoint.main(["--check"]) == 0
    assert not [entry.path for entry in entries if ",." in " ".join(entry.note.split())]
    assert all(e.package == registry.SECTIONS_PACKAGE for e in entries if e.kind == "section")
    assert registry.plan_package_of("src/nv_maser/model/loss.py", owners) == "twin-control-shell"
    assert registry.plan_package_of("studies/design_basis/imaging/sslib.py", owners) == "twin-imaging-core"
    assert registry.plan_package_of("nowhere/at/all.py", owners) is None


def test_repointing_rewrites_owner_and_wave_and_nothing_else() -> None:
    from . import repoint

    owners = {"src/nv_maser/physics/thermal.py": "twin-pump-heat"}
    waves = {"twin-pump-heat": 6, "twin-control-shell": 11}
    module = (
        "kind: module\ntarget: src/nv_maser/physics/thermal.py\npackage: twin-rf-emi\n"
        "disposition: replace\nnote: >-\n  Replaced by the heat models.\n"
    )
    once = repoint.repointed(module, owners, waves)
    assert once == module.replace("package: twin-rf-emi", "package: twin-pump-heat\nwave: 6")
    assert repoint.repointed(once, owners, waves) == once, "idempotent"
    section = (
        "kind: section\ntarget: thermal\npackage: twin-pump-heat\ndisposition: retire\n"
        "software_only: false\nnote: >-\n  Old heat model, then handed to twin-rx-chain, which removes the section.\n"
    )
    moved = repoint.repointed(section, owners, waves)
    assert "package: twin-control-shell\nwave: 11\n" in moved
    assert "twin-rx-chain" not in moved and "orphaned once its module is gone" in " ".join(moved.split())
    assert repoint.repointed(moved, owners, waves) == moved
    # a hand-over that followed a comma leaves no comma behind, and an earlier ",." is repaired
    comma = section.replace("Old heat model, then handed", "Moved to maser/dynamics/, then handed")
    assert "maser/dynamics/. The section itself stays" in " ".join(repoint.repointed(comma, owners, waves).split())
    left_behind = moved.replace("Old heat model.", "Moved to maser/dynamics/,.")
    assert "maser/dynamics/. The section" in " ".join(repoint.repointed(left_behind, owners, waves).split())
    # the sentence names the wave of the plan in force: a revision that moves the package is followed
    later = " ".join(repoint.repointed(moved, owners, {**waves, "twin-control-shell": 12}).split())
    assert "wave: 12" in later and later.endswith("removes the legacy sections in wave 12.")
    assert later.count("The section itself stays") == 1 and "wave 11" not in later
    with pytest.raises(RegistryError, match="no row of table 10.1"):
        repoint.repointed(module.replace("thermal.py", "unknown.py"), owners, waves)
    with pytest.raises(RegistryError, match="not a twin package of the plan"):
        repoint.repointed(module, {"src/nv_maser/physics/thermal.py": "hw-gate"}, waves)


# ── The old imaging stack is gone; its sections stay, orphaned ───────────────────

OLD_IMAGING_STACK = (
    "single_sided_magnet", "surface_coil", "depth_profile", "snr_calculator", "probe",
    "pulse_sequence", "depth_limit_calculator", "field_tolerance_calculator", "planar_gradient",
    "phase4_validator", "phase6_validator", "phase9_validator", "magpylib_adapter",
    "reconstruction", "artifact_characterizer", "mri_forward_3d", "mri_recon_3d", "epg_adapter",
    "mrzero_adapter", "sigpy_adapter", "susceptibility_adapter", "direct_nv_readout",
    "t1t2_estimator",
)
ORPHANED_SECTIONS = ("depth_profile", "single_sided_magnet", "surface_coil", "susceptibility")


def test_the_old_imaging_stack_is_gone_with_its_entries(entries: list[Entry]) -> None:
    """The 23 modules that set slice, gradient and bandwidth independently (wave 2)."""
    assert len(OLD_IMAGING_STACK) == len(set(OLD_IMAGING_STACK)) == 23
    present = [m for m in OLD_IMAGING_STACK if (REPO / "src/nv_maser/physics" / f"{m}.py").exists()]
    assert not present, present
    registered = [e.target for e in entries if e.kind == "module" and Path(e.target).stem in OLD_IMAGING_STACK]
    assert not registered, registered
    assert not [m for m in OLD_IMAGING_STACK if (registry.HERE / "modules/physics" / f"{m}.yaml").exists()]
    importers = {
        name: sorted(imported)
        for name, imported in registry.import_map().items()
        if any(i.rsplit(".", 1)[-1] in OLD_IMAGING_STACK and i.startswith("nv_maser.physics.") for i in imported)
    }
    assert not importers, importers
    # the import map knows only modules that exist: ask for the deleted names themselves, and
    # in the studies too (a committed study imported surface_coil and stopped running)
    broken = registry.importers_of([f"nv_maser.physics.{m}" for m in OLD_IMAGING_STACK])
    assert not broken, f"these files import a deleted module: {broken}"
    assert not (REPO / "tests/_smoke_recon.py").exists()
    assert (REPO / "src/nv_maser/imaging/head.py").is_file(), "its successor is the imaging calculator"


def test_the_sections_of_the_old_imaging_stack_are_registered_as_orphaned(entries: list[Entry]) -> None:
    sections = {e.target: e for e in entries if e.kind == "section"}

    for name in ORPHANED_SECTIONS:
        entry = sections[name]
        assert entry.package == "twin-control-shell" and entry.wave == 11
        assert entry.disposition == "retire" and not entry.software_only
        assert "Orphaned:" in entry.note and "twin-imaging-core, wave 2" in entry.note
    assert set(ORPHANED_SECTIONS) <= set(registry.config_sections()), "the sections themselves stay"


def test_strict_expected_failures_and_defect_entries_agree(entries: list[Entry]) -> None:
    """Every xfail is strict and registered; an entry whose test passes or is gone fails."""
    problems = registry.defect_problems(entries)
    assert not problems, "\n".join(problems)


def test_software_only_sections_hold_no_device_number(entries: list[Entry]) -> None:
    """The mark means what it says: no field of such a section is named with a
    physical unit, and the section is kept, fixed or re-pointed, not replaced."""
    marked = [e for e in entries if e.kind == "section" and e.software_only]
    assert marked, "premise: some sections are software only"
    wrong = [e.target for e in marked if e.disposition in ("replace", "retire")]
    assert not wrong, f"software-only sections cannot be replaced by physics: {wrong}"
    with_units = {
        e.target: registry.fields_with_a_unit(registry.section_fields(e.target)) for e in marked
    }
    with_units = {section: names for section, names in with_units.items() if names}
    assert not with_units, f"fields named with a physical unit: {with_units}"


def test_a_field_named_with_a_unit_is_recognised() -> None:
    """The dashboard's colour range was the old operating point in a 'software-only' section."""
    assert registry.fields_with_a_unit(registry.section_fields("viz")) == ["field_range_tesla"]
    assert registry.fields_with_a_unit(
        ["b0_tesla", "b0_gradient_ppm_per_mm", "laser_power_w", "temperature_k",
         "mode_volume_cm3", "cavity_frequency_ghz", "max_current_amps", "lna_gain_db"]
    ) == ["b0_tesla", "b0_gradient_ppm_per_mm", "laser_power_w", "temperature_k",
          "mode_volume_cm3", "cavity_frequency_ghz", "max_current_amps", "lna_gain_db"]
    assert registry.fields_with_a_unit(
        ["epochs", "learning_rate", "lr_gamma", "weight_decay", "checkpoint_dir", "top_k_modes",
         "colormap", "dropout", "mlp_hidden_dims", "update_interval_ms"]
    ) == []


# ── The physics package re-exports nothing ────────────────────────────────────


def test_the_physics_package_exports_no_name() -> None:
    physics = importlib.import_module("nv_maser.physics")

    assert physics.__all__ == []
    public = [name for name in vars(physics) if not name.startswith("_")]
    # Sub-modules that something imported appear as attributes; names do not.
    assert all(
        getattr(physics, name).__name__ == f"nv_maser.physics.{name}" for name in public
    ), public


def test_nothing_takes_a_name_from_the_physics_package() -> None:
    """Deleting a physics module must never break an unrelated import.

    Code and text (docstrings are examples that readers copy) are searched.
    """
    through_package = sorted(
        name
        for name, imported in registry.import_map().items()
        if "nv_maser.physics" in imported
    )
    assert not through_package, f"import the module, not the package: {through_package}"

    patterns = [
        re.compile(r"from\s+nv_maser\.physics\s+import"),
        re.compile(r"from\s+\.physics\s+import"),
    ]
    lines = [
        f"{path.relative_to(REPO).as_posix()}:{number}"
        for top in ("src", "tests", "scripts")
        for path in sorted((REPO / top).rglob("*.py"))
        if "__pycache__" not in path.parts
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if any(pattern.search(line) for pattern in patterns)
    ]
    assert lines == []


# ── What wave 1 retired stays retired ─────────────────────────────────────────


@pytest.mark.parametrize(
    "name",
    [
        "src/nv_maser/rl/probe_env.py",
        "scripts/breakthrough_validation_study.py",
        "scripts/real_3d_shimming_study.py",
        "tests/test_probe_env.py",
    ],
)
def test_retired_file_is_absent(name: str) -> None:
    assert not (REPO / name).exists(), f"{name} was retired with its registry entry"


# ── The documents of the old concept say that they are superseded ─────────────

SUPERSEDED_DOCUMENTS = (
    "README.md",
    "docs/RESULTS.md",
    "docs/ARCHITECTURE.md",
    "docs/research/handheld-maser-probe-architecture.md",
)


# The operating point of the retired concept: history, not design numbers.
RETIRED_CONCEPT = {"50 mT", "1.47 GHz"}

# A number with a unit of the device, as the banners and status notes write it.
QUANTITY = re.compile(r"(?<![\w.,])(\d[\d,]*(?:\.\d+)?) (mT|T|GHz|MHz|kHz|Hz|mm|m|K|W|dB)\b")


@pytest.fixture(scope="module")
def basis() -> dict:
    """The design basis, read as plain YAML (the twin's loader arrives with twin-basis)."""
    path = REPO / "docs" / "design-basis" / "design_basis.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def quantities(text: str) -> set[str]:
    return {f"{number} {unit}" for number, unit in QUANTITY.findall(text)}


@pytest.mark.parametrize("name", SUPERSEDED_DOCUMENTS)
def test_superseded_document_opens_with_the_banner(name: str, basis: dict) -> None:
    """A reader must learn within the first lines that the numbers are retired.

    The banner states the operating point of the maser module. Those two
    numbers are read from the design basis here, so that a corrected basis
    fails this test instead of leaving the documents wrong.
    """
    head = "\n".join((REPO / name).read_text(encoding="utf-8").splitlines()[:12])
    for phrase in (
        "superseded",
        "DESIGN_BASIS.md",
        "2026-12-29",
        "retired 50 mT",
        "the maser is not in the imaging path",
        "Nothing has been built or measured",
    ):
        assert phrase in head, f"{name}: the banner lacks {phrase!r}"
    banner = next(line for line in head.splitlines() if "superseded" in line)
    from_the_basis = {
        f"{basis['maser_b0_T'] * 1e3:.2f} mT",
        f"{basis['maser_frequency_Hz'] / 1e9:.3f} GHz",
    }
    assert from_the_basis <= quantities(banner), f"{name}: {from_the_basis} of the basis"
    assert quantities(banner) == from_the_basis | RETIRED_CONCEPT, (
        f"{name}: a design number in the banner must be read from the basis in this test"
    )


def test_the_note_of_adr_017_cites_the_distance_of_the_basis(basis: dict) -> None:
    text = (REPO / "docs/adr/ADR-017-probe-shimming-env-design.md").read_text(encoding="utf-8")
    note = next(line for line in text.splitlines() if line.startswith("> **Status note"))
    assert "**Status:** Superseded" in text
    distance = f"{basis['sys_maser_module_distance_no_can_min_m']:g} m"
    assert quantities(note) == {distance}


def test_quantities_are_found_as_the_documents_write_them() -> None:
    assert quantities("at 452.10 mT and 9.800 GHz, 3.2 m or more; 35 to 1e6 times; ADR-035") == {
        "452.10 mT", "9.800 GHz", "3.2 m"
    }
    assert quantities("the retired 50 mT, 1.47 GHz concept (note of 2026-12-29)") == RETIRED_CONCEPT


# ── The rules themselves ──────────────────────────────────────────────────────


def _entry(kind: str, target: str, package: str = "twin-control") -> Entry:
    return Entry(
        path=registry.expected_path(kind, target),
        kind=kind,
        target=target,
        package=package,
        note="x",
        disposition="retire",
    )


def test_a_module_without_an_entry_is_reported() -> None:
    problems = registry.target_problems([], ["src/nv_maser/physics/new.py"], [])
    assert problems == [
        "module src/nv_maser/physics/new.py has no entry: add modules/physics/new.yaml "
        "naming the package that acts on it"
    ]


def test_an_entry_without_its_module_is_reported() -> None:
    gone = _entry("module", "src/nv_maser/rl/probe_env.py")
    assert registry.target_problems([gone], [], []) == [
        "module src/nv_maser/rl/probe_env.py is gone: delete modules/rl/probe_env.yaml"
    ]


def test_sections_are_strict_in_both_directions() -> None:
    kept = _entry("section", "nv")
    gone = _entry("section", "thermal")
    assert registry.target_problems([kept, gone], [], ["nv", "viz"]) == [
        "section viz has no entry: add sections/viz.yaml naming the package that acts on it",
        "section thermal is gone: delete sections/thermal.yaml",
    ]


def test_modules_are_found_in_the_three_old_namespaces(tmp_path: Path) -> None:
    for name in (
        "src/nv_maser/physics/a.py",
        "src/nv_maser/physics/__init__.py",
        "src/nv_maser/rl/b.py",
        "scripts/c.py",
        "src/nv_maser/model/not_legacy.py",
        "src/nv_maser/physics/__pycache__/a.py",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    assert registry.legacy_modules(tmp_path) == [
        "scripts/c.py",
        "src/nv_maser/physics/__init__.py",
        "src/nv_maser/physics/a.py",
        "src/nv_maser/rl/b.py",
    ]


def test_a_defect_entry_is_named_after_its_test_file_and_a_hash_of_the_test_id() -> None:
    """Derived from the target, so that two packages never collide, and short."""
    one = registry.expected_path("defect", "tests/test_sample.py::TestA::test_b")
    other = registry.expected_path("defect", "tests/test_sample.py::TestA::test_c")
    assert re.fullmatch(r"defects/test_sample\.[0-9a-f]{8}\.yaml", one)
    assert one != other
    assert one == registry.expected_path("defect", "tests/test_sample.py::TestA::test_b")


def test_the_summary_refuses_a_package_key_that_is_not_in_the_plan(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as stopped:
        registry._main(["--package", "nope"])
    assert stopped.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
    assert registry._main(["--package", "twin-maser-dynamics"]) == 0
    listed = capsys.readouterr().out.splitlines()
    assert any(line.startswith("defect") for line in listed)
    assert any(line.endswith("src/nv_maser/physics/spectral_maxwell_bloch.py") for line in listed)


GOOD = """\
kind: module
target: src/nv_maser/physics/thermal.py
package: twin-pump-heat
wave: 6
disposition: replace
note: Replaced by the finite-element heat models.
"""


def test_a_good_entry_parses() -> None:
    entry = parse_entry(GOOD, "modules/physics/thermal.yaml")
    assert (entry.kind, entry.package, entry.disposition) == ("module", "twin-pump-heat", "replace")
    assert entry.wave == registry.WAVES["twin-pump-heat"]


@pytest.mark.parametrize(
    ("text", "path", "message"),
    [
        (GOOD.replace("twin-pump-heat", "hw-foundation"), "modules/physics/thermal.yaml",
         "not a twin package"),
        (GOOD.replace("twin-pump-heat", "someone"), "modules/physics/thermal.yaml",
         "not a twin package"),
        (GOOD.replace("twin-pump-heat", "twin-rf-emi"), "modules/physics/thermal.yaml",
         "not a twin package"),
        (GOOD.replace("wave: 6", "wave: 5"), "modules/physics/thermal.yaml", "'wave' must be 6"),
        (GOOD.replace("wave: 6", "wave: true"), "modules/physics/thermal.yaml", "'wave' must be 6"),
        (GOOD.replace("wave: 6\n", ""), "modules/physics/thermal.yaml", "exactly the keys"),
        (GOOD.replace("replace", "postpone"), "modules/physics/thermal.yaml", "disposition"),
        (GOOD + "owner: nobody\n", "modules/physics/thermal.yaml", "exactly the keys"),
        (GOOD.replace("note: Replaced by the finite-element heat models.\n", ""),
         "modules/physics/thermal.yaml", "exactly the keys"),
        (GOOD, "modules/physics/heat.yaml", "belongs in modules/physics/thermal.yaml"),
        (GOOD.replace("src/nv_maser/physics/thermal.py", "src/nv_maser/model/loss.py"),
         "modules/physics/thermal.yaml", "not a module of"),
        (GOOD.replace("kind: module", "kind: wish"), "modules/physics/thermal.yaml", "'kind'"),
        ("- a\n- b\n", "modules/physics/thermal.yaml", "expected a mapping"),
        ("kind: [", "modules/physics/thermal.yaml", "not valid YAML"),
        ("kind: section\ntarget: nv\npackage: twin-maser-core\nwave: 3\ndisposition: fix\n"
         "software_only: perhaps\nnote: x\n", "sections/nv.yaml", "software_only"),
        ("kind: defect\ntarget: tests/test_a.py::test_b\npackage: twin-control\nwave: 8\n"
         "audit: ''\nnote: x\n", "defects/test_a.a9f6a5ab.yaml", "'audit'"),
        ("kind: defect\ntarget: tests/test_a.py::test_b\npackage: twin-control\nwave: 8\n"
         "audit: y\nnote: x\n", "defects/test_a.test_b.yaml",
         "belongs in defects/test_a.a9f6a5ab.yaml"),
    ],
)
def test_a_malformed_entry_is_refused(text: str, path: str, message: str) -> None:
    with pytest.raises(RegistryError, match=re.escape(message)):
        parse_entry(text, path)


def _write_tests(root: Path, body: str) -> None:
    path = root / "tests" / "test_sample.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8", newline="\n")


DEFECT = Entry(
    path=registry.expected_path("defect", "tests/test_sample.py::TestA::test_b"),
    kind="defect",
    target="tests/test_sample.py::TestA::test_b",
    package="twin-maser-core",
    note="x",
    audit="y",
)


def test_a_registered_strict_expected_failure_is_accepted(tmp_path: Path) -> None:
    _write_tests(
        tmp_path,
        "import pytest\n\nclass TestA:\n"
        "    @pytest.mark.xfail(strict=True, raises=AssertionError,\n"
        "                       reason='known legacy defect (twin-maser-core): x')\n"
        "    def test_b(self):\n        assert False\n",
    )
    assert registry.defect_problems([DEFECT], tmp_path) == []


def test_an_expected_failure_needs_strictness_an_entry_and_its_package(tmp_path: Path) -> None:
    _write_tests(
        tmp_path,
        "import pytest\n\nclass TestA:\n"
        "    @pytest.mark.xfail(raises=AssertionError, reason='known legacy defect (twin-control): x')\n"
        "    def test_b(self):\n        assert False\n\n"
        "@pytest.mark.xfail(strict=True, raises=AssertionError, reason='flaky')\n"
        "def test_c():\n    assert False\n\n"
        "def test_d():\n    pytest.xfail('later')\n",
    )
    assert registry.defect_problems([DEFECT], tmp_path) == [
        "tests/test_sample.py:13: xfail is allowed only as @pytest.mark.xfail(strict=True, "
        "reason=...) on a test function with a defect entry",
        "tests/test_sample.py::TestA::test_b: an expected failure must be strict=True",
        "tests/test_sample.py::TestA::test_b: the reason must start with "
        "'known legacy defect (twin-maser-core)'",
        "tests/test_sample.py::test_c: expected failure without an entry: add "
        + registry.expected_path("defect", "tests/test_sample.py::test_c"),
    ]


MARK = "@pytest.mark.xfail(strict=True, raises=AssertionError, reason='known legacy defect (twin-maser-core): x')"


@pytest.mark.parametrize(
    ("mark", "body", "message"),
    [
        (MARK.replace("strict=True, ", "strict=True, run=False, "), "assert False",
         "nothing else (found: run)"),
        (MARK.replace("(strict=True", "(True, strict=True"), "assert False",
         "nothing else (found: a condition)"),
        (MARK.replace("(strict=True", "('sys.platform == \"win32\"', strict=True"), "assert False",
         "nothing else (found: a condition)"),
        (MARK.replace(" raises=AssertionError,", ""), "assert False",
         "needs raises=AssertionError"),
        (MARK.replace("AssertionError", "Exception"), "assert False",
         "needs raises=AssertionError"),
        (MARK, "assert 1 > 0, 'premise'\n        assert False",
         "exactly one assert statement (found 2)"),
        (MARK, "raise AssertionError", "exactly one assert statement (found 0)"),
    ],
    ids=["run-false", "condition", "string-condition", "no-raises", "raises-other",
         "premise", "no-assert"],
)
def test_an_expected_failure_can_fail_for_its_defect_only(
    tmp_path: Path, mark: str, body: str, message: str
) -> None:
    """No condition, no run=False, no premise: the marker must not outlive the defect."""
    _write_tests(
        tmp_path,
        f"import pytest\n\nclass TestA:\n    {mark}\n    def test_b(self):\n        {body}\n",
    )
    problems = registry.defect_problems([DEFECT], tmp_path)
    assert len(problems) == 1 and message in problems[0], problems


def test_a_defect_entry_whose_test_is_repaired_or_gone_is_reported(tmp_path: Path) -> None:
    _write_tests(tmp_path, "class TestA:\n    def test_b(self):\n        assert True\n")
    assert registry.defect_problems([DEFECT], tmp_path) == [
        "tests/test_sample.py::TestA::test_b is not an expected failure (repaired or "
        f"removed): delete {DEFECT.path}"
    ]


def test_an_import_of_a_deleted_module_is_found_in_a_study(tmp_path: Path) -> None:
    files = {
        "src/nv_maser/physics/__init__.py": "",
        "src/nv_maser/physics/grid.py": "",
        "studies/design_basis/panel/s2/run.py": (
            "def check():\n    from nv_maser.physics.surface_coil import snr_per_voxel\n"
        ),
        "studies/validation/S99/run.py": "import nv_maser.physics.grid\n",
        # Written in two parts so that the text search of another test does not find this line.
        "tests/test_y.py": "from nv_maser." + "physics import depth_profile\n",
    }
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    gone = ["nv_maser.physics.surface_coil", "nv_maser.physics.depth_profile"]

    assert registry.importers_of(gone, tmp_path) == {
        "studies/design_basis/panel/s2/run.py": ["nv_maser.physics.surface_coil"],
        "tests/test_y.py": ["nv_maser.physics.depth_profile"],
    }
    assert "studies" in registry.IMPORTING_TREES
    assert registry.import_map(tmp_path)["studies/validation/S99/run.py"] == {"nv_maser.physics.grid"}


def test_the_import_map_resolves_relative_and_package_imports(tmp_path: Path) -> None:
    files = {
        "src/nv_maser/physics/__init__.py": "",
        "src/nv_maser/physics/grid.py": "",
        "src/nv_maser/physics/cavity.py": "from .grid import G\nfrom ..config import C\n",
        "src/nv_maser/rl/__init__.py": "from .env import E\n",
        "src/nv_maser/rl/env.py": "def f():\n    from ..physics.cavity import x\n",
        # Written in two parts so that the text search above does not find this line.
        "src/nv_maser/api/server.py": "from nv_maser." + "physics import cavity\nimport os\n",
        "scripts/__init__.py": "",
        "scripts/study.py": "import nv_maser.physics.grid\nfrom nv_maser.rl import E\n",
        "tests/test_x.py": "from scripts.study import main\n",
    }
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    found = {name: sorted(v) for name, v in registry.import_map(tmp_path).items() if v}
    assert found == {
        "scripts/study.py": ["nv_maser.physics.grid", "nv_maser.rl"],
        "src/nv_maser/api/server.py": ["nv_maser.physics", "nv_maser.physics.cavity"],
        "src/nv_maser/physics/cavity.py": ["nv_maser.physics.grid"],
        "src/nv_maser/rl/__init__.py": ["nv_maser.rl.env"],
        "src/nv_maser/rl/env.py": ["nv_maser.physics.cavity"],
        "tests/test_x.py": ["scripts.study"],
    }
