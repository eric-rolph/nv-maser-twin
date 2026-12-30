"""The registry of legacy code: what is left of the old concept, and who acts on it.

One small YAML file per entry (see ``README.md`` in this folder), so that the
packages of one wave delete or re-assign different files:

* ``modules/<namespace>/<name>.yaml``: one module of the old namespaces
  ``src/nv_maser/physics``, ``src/nv_maser/rl`` and ``scripts``;
* ``sections/<name>.yaml``: one section of ``SimConfig``;
* ``defects/<test file>.<hash>.yaml``: one test that is a strict expected
  failure because it exposes a defect of legacy code.

The rules are enforced by ``test_registry.py``. This module only reads: it
finds the targets in the tree, loads the entries and builds the import map of
the legacy namespaces. Run it for a summary::

    python tests/known_legacy/registry.py                 # counts per package
    python tests/known_legacy/registry.py --package KEY   # the entries of one package
    python tests/known_legacy/registry.py --imports       # who imports which legacy module
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import re
import sys
from collections.abc import Iterator
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

# The twin packages of the rebuild plan, revision 2 (docs/design-basis/REBUILD_PLAN.md,
# section 6), each with the wave it runs in (section 4). An entry names the
# package that acts on its target next, and that package's wave. A test
# compares this table with the headings of the plan.
WAVES = {
    "twin-basis": 1,
    "twin-legacy-cut": 1,
    "basis-reissue": 2,
    "twin-imaging-core": 2,
    "twin-basis-adopt": 3,
    "twin-maser-core": 3,
    "twin-plate": 4,
    "twin-rx-chain": 4,
    "twin-resonator": 5,
    "twin-coil-eddy": 5,
    "twin-magnet-xa": 5,
    "twin-pump-heat": 6,
    "twin-head-env": 6,
    "twin-lock": 7,
    "twin-vscan": 7,
    "twin-control": 8,
    "twin-structure": 8,
    "twin-acquire": 10,
    "twin-maser-dynamics": 10,
    "twin-commission": 11,
    "twin-control-shell": 11,
    "twin-asbuilt": 12,
    "twin-docs": 13,
    "twin-release": 14,
}
PACKAGES = tuple(WAVES)
# Keys of the first plan that revision 2 dropped; no entry may name one.
FIRST_PLAN_ONLY = ("twin-rf-emi", "twin-head-eddy")
PLAN = REPO / "docs" / "design-basis" / "REBUILD_PLAN.md"
# Every legacy section of SimConfig is removed by this package (plan, section 2.4);
# until then a section whose module is gone stays registered as orphaned.
SECTIONS_PACKAGE = "twin-control-shell"

# Dispositions of the plan (its section 9).
DISPOSITIONS = ("keep", "fix", "re-point", "replace", "retire")

# Folder of the old namespace -> folder of its entries under modules/.
NAMESPACES = {
    "src/nv_maser/physics": "physics",
    "src/nv_maser/rl": "rl",
    "scripts": "scripts",
}

KEYS = {
    "module": {"kind", "target", "package", "wave", "disposition", "note"},
    "section": {"kind", "target", "package", "wave", "disposition", "software_only", "note"},
    "defect": {"kind", "target", "package", "wave", "audit", "note"},
}

# A configuration field named with a physical unit holds a number of the
# device or of its model; a section marked software_only has none.
UNIT_IN_NAME = re.compile(
    r"(^|_)(tesla|mm|cm3|m2|nm|hz|khz|mhz|ghz|mw|dbm|db|ppm|amps|ohm|uh|deg|pct)(_|$)"
    r"|_(k|w|c|t)$"
)

# The reason of a strict expected failure starts with this and the package key.
XFAIL_REASON_PREFIX = "known legacy defect"


class RegistryError(ValueError):
    """An entry file is malformed."""


@dataclasses.dataclass(frozen=True)
class Entry:
    path: str  # of the entry file, relative to this folder
    kind: str
    target: str
    package: str
    note: str
    wave: int = 0  # of the package, as the plan schedules it
    disposition: str = ""
    software_only: bool = False
    audit: str = ""


def expected_path(kind: str, target: str) -> str:
    """Where the entry of *target* lives: the file name follows from the target."""
    if kind == "section":
        return f"sections/{target}.yaml"
    if kind == "module":
        for folder, short in NAMESPACES.items():
            if target.startswith(folder + "/") and target.endswith(".py"):
                inner = target[len(folder) + 1 : -len(".py")]
                return f"modules/{short}/{inner.replace('/', '.')}.yaml"
        raise RegistryError(f"{target}: not a module of {sorted(NAMESPACES)}")
    if kind == "defect":
        # Short and still derived from the target: a test id in the file name
        # made the longest path of the repository 140 characters.
        stem = Path(target.partition("::")[0]).stem
        digest = hashlib.sha1(target.encode("utf-8")).hexdigest()[:8]
        return f"defects/{stem}.{digest}.yaml"
    raise RegistryError(f"unknown kind {kind!r}")


def parse_entry(text: str, path: str) -> Entry:
    """One entry from the text of its file; strict about keys and values."""
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise RegistryError(f"{path}: not valid YAML: {exc}") from exc
    if not isinstance(doc, dict):
        raise RegistryError(f"{path}: expected a mapping")
    kind = doc.get("kind")
    if kind not in KEYS:
        raise RegistryError(f"{path}: 'kind' must be one of {sorted(KEYS)}")
    if set(doc) != KEYS[kind]:
        raise RegistryError(
            f"{path}: a {kind} entry has exactly the keys {sorted(KEYS[kind])}, "
            f"found {sorted(map(str, doc))}"
        )
    for key in ("target", "package", "note"):
        if not isinstance(doc[key], str) or not doc[key].strip():
            raise RegistryError(f"{path}: '{key}' must be a non-empty string")
    if doc["package"] not in PACKAGES:
        raise RegistryError(
            f"{path}: 'package' {doc['package']!r} is not a twin package of the plan"
        )
    if isinstance(doc["wave"], bool) or doc["wave"] != WAVES[doc["package"]]:
        raise RegistryError(
            f"{path}: 'wave' must be {WAVES[doc['package']]}, the wave of {doc['package']} "
            f"in the plan, found {doc['wave']!r}"
        )
    if kind in ("module", "section") and doc["disposition"] not in DISPOSITIONS:
        raise RegistryError(f"{path}: 'disposition' must be one of {list(DISPOSITIONS)}")
    if kind == "section" and not isinstance(doc["software_only"], bool):
        raise RegistryError(f"{path}: 'software_only' must be true or false")
    if kind == "defect" and (not isinstance(doc["audit"], str) or not doc["audit"].strip()):
        raise RegistryError(f"{path}: 'audit' must cite the finding or the source of the defect")
    wanted = expected_path(kind, doc["target"])
    if path != wanted:
        raise RegistryError(f"{path}: the entry of {doc['target']!r} belongs in {wanted}")
    return Entry(
        path=path,
        kind=kind,
        target=doc["target"],
        package=doc["package"],
        note=" ".join(doc["note"].split()),
        wave=doc["wave"],
        disposition=doc.get("disposition", ""),
        software_only=doc.get("software_only", False),
        audit=" ".join(str(doc.get("audit", "")).split()),
    )


def entry_files(root: Path = HERE) -> list[str]:
    """The entry files below *root*, as sorted POSIX paths relative to it."""
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*.yaml"))


def load(root: Path = HERE) -> list[Entry]:
    """Every entry of the registry at *root*."""
    return [
        parse_entry((root / name).read_text(encoding="utf-8"), name)
        for name in entry_files(root)
    ]


def legacy_modules(repo: Path = REPO) -> list[str]:
    """The Python modules of the old namespaces, as repository paths."""
    found = []
    for folder in NAMESPACES:
        for path in (repo / folder).rglob("*.py"):
            if "__pycache__" not in path.parts:
                found.append(path.relative_to(repo).as_posix())
    return sorted(found)


def config_sections() -> list[str]:
    """The sections of SimConfig, read from the model (not from the file layout)."""
    from nv_maser.config import SimConfig

    return sorted(SimConfig.model_fields)


def section_fields(section: str) -> list[str]:
    """The field names of one section of SimConfig (none for a plain value)."""
    from nv_maser.config import SimConfig

    model = SimConfig.model_fields[section].annotation
    return list(getattr(model, "model_fields", {}))


def plan_packages(text: str | None = None) -> dict[str, int]:
    """The twin packages of the plan and their waves, read from the headings of its section 6."""
    text = PLAN.read_text(encoding="utf-8") if text is None else text
    found = re.findall(r"^### 6\.\d+ ([a-z][a-z0-9-]*) \(twin repository, wave (\d+)\)$", text, flags=re.M)
    return {key: int(wave) for key, wave in found}


def plan_dispositions(text: str | None = None) -> dict[str, str]:
    """Repository path -> package, from the table of section 10.1 of the plan ('every tracked file').

    A cell such as ``src/nv_maser/physics/{cavity,constants}.py`` stands for
    one path per name between the braces; ``**`` and ``*`` are kept as they
    are (see :func:`plan_package_of`).
    """
    text = PLAN.read_text(encoding="utf-8") if text is None else text
    start = text.index("### 10.1 Twin: every tracked file")
    table = text[start : text.index("\n### ", start + 10)]
    owners: dict[str, str] = {}
    for line in table.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 5 or not cells[0].startswith("`") or cells[3] not in WAVES:
            continue
        pattern = cells[0].strip("`")
        braces = re.search(r"\{([^{}]*)\}", pattern)
        names = braces.group(1).split(",") if braces else [""]
        for name in names:
            path = pattern[: braces.start()] + name + pattern[braces.end() :] if braces else pattern
            owners[path] = cells[3]
    return owners


def plan_package_of(target: str, owners: dict[str, str]) -> str | None:
    """The package the plan names for a repository path; None when no row covers it."""
    if target in owners:
        return owners[target]
    for pattern, package in owners.items():
        if pattern.endswith("/**") and target.startswith(pattern[:-2]):
            return package
    return None


def fields_with_a_unit(names: list[str]) -> list[str]:
    return [name for name in names if UNIT_IN_NAME.search(name)]


# ── Import map ────────────────────────────────────────────────────────────────


def _dotted(path: str) -> tuple[str, bool]:
    """Dotted name of a repository file, and whether it is a package."""
    parts = list(Path(path).with_suffix("").parts)
    if parts[:1] == ["src"]:
        parts = parts[1:]
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    return ".".join(parts), is_package


def _imported_names(tree: ast.AST, module: str, is_package: bool) -> Iterator[str]:
    """Dotted names that the code of *tree* imports, relative imports resolved."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = module.split(".")
                if not is_package:
                    base = base[:-1]
                base = base[: len(base) - (node.level - 1)]
                stem = ".".join(base + ([node.module] if node.module else []))
            else:
                stem = node.module or ""
            yield stem
            for alias in node.names:
                yield f"{stem}.{alias.name}"


def legacy_imports(path: str, repo: Path = REPO) -> set[str]:
    """The legacy modules and packages that the file at *path* imports.

    Names are dotted (``nv_maser.physics.cavity``, ``scripts.run_sweep``). A
    package itself (``nv_maser.physics``) is reported when a name is taken
    from it and not from one of its modules. Imports inside functions count:
    they fail just the same when the module is deleted.
    """
    tree = ast.parse((repo / path).read_text(encoding="utf-8"))
    module, is_package = _dotted(path)
    known = {_dotted(name)[0] for name in legacy_modules(repo)}
    return {name for name in _imported_names(tree, module, is_package) if name in known} - {
        module
    }


#: Top-level folders whose Python files are searched for imports of legacy modules.
IMPORTING_TREES = ("src", "scripts", "tests", "benchmarks", "studies")


def import_map(repo: Path = REPO) -> dict[str, set[str]]:
    """file -> legacy modules it imports, for the package, the scripts, the tests and the studies.

    The studies count: a committed study that imports a legacy module stops
    running, with its documented command, the day the module is deleted.
    """
    files = sorted(
        p.relative_to(repo).as_posix()
        for top in IMPORTING_TREES
        for p in (repo / top).rglob("*.py")
        if "__pycache__" not in p.parts
    )
    return {name: legacy_imports(name, repo) for name in files}



def importers_of(dotted: list[str], repo: Path = REPO) -> dict[str, list[str]]:
    """file -> the names of *dotted* that it imports, whether those modules still exist or not.

    :func:`import_map` knows only modules that are present, so it cannot see
    what a deletion broke. This asks the other way round: who imports
    ``nv_maser.physics.surface_coil``, a module that is gone?
    """
    wanted = set(dotted)
    found: dict[str, list[str]] = {}
    for top in IMPORTING_TREES:
        for path in sorted((repo / top).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            name = path.relative_to(repo).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"))
            hits = sorted(wanted & set(_imported_names(tree, *_dotted(name))))
            if hits:
                found[name] = hits
    return found


# ── Rules ─────────────────────────────────────────────────────────────────────


def target_problems(entries: list[Entry], modules: list[str], sections: list[str]) -> list[str]:
    """What breaks the rule 'every target has exactly one entry and the reverse'.

    Strict in both directions: a module or section without an entry is
    reported, and so is an entry whose module or section is gone. Two entries
    for one target cannot exist: the file name follows from the target
    (``expected_path``), and ``parse_entry`` refuses any other name.
    """
    problems = []
    for kind, present in (("module", modules), ("section", sections)):
        listed = [e.target for e in entries if e.kind == kind]
        for target in sorted(set(present) - set(listed)):
            problems.append(
                f"{kind} {target} has no entry: add {expected_path(kind, target)} "
                "naming the package that acts on it"
            )
        for target in sorted(set(listed) - set(present)):
            problems.append(
                f"{kind} {target} is gone: delete {expected_path(kind, target)}"
            )
    return problems


@dataclasses.dataclass(frozen=True)
class ExpectedFailure:
    strict: bool
    reason: str
    form: tuple[str, ...]  # what else is wrong with the mark or with the test


def _form_problems(decorator: ast.expr, test: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """What keeps an expected failure from failing for its defect and nothing else."""
    problems = []
    args = decorator.args if isinstance(decorator, ast.Call) else []
    keywords = (
        {k.arg: k.value for k in decorator.keywords} if isinstance(decorator, ast.Call) else {}
    )
    extra = sorted(str(name) for name in set(keywords) - {"strict", "reason", "raises"})
    if args or extra:
        found = ["a condition"] * bool(args) + extra
        problems.append(
            "the mark takes strict=True, reason=... and raises=AssertionError and nothing "
            f"else (found: {', '.join(found)}): a condition or run=False switches the test off"
        )
    raises = keywords.get("raises")
    if not (isinstance(raises, ast.Name) and raises.id == "AssertionError"):
        problems.append(
            "the mark needs raises=AssertionError, so that an error is not taken for the defect"
        )
    asserts = sum(isinstance(node, ast.Assert) for node in ast.walk(test))
    if asserts != 1:
        problems.append(
            f"an expected failure states its defect in exactly one assert statement (found "
            f"{asserts}): an assertion that holds today is a premise, and a repair that "
            "breaks the premise would leave the marker in place"
        )
    return problems


def expected_failures(repo: Path = REPO) -> tuple[dict[str, ExpectedFailure], list[str]]:
    """The tests marked as expected failures, and every other use of xfail.

    Returns ``{test id: ExpectedFailure}`` for ``@pytest.mark.xfail`` on a
    test function, and ``file:line`` for uses the registry cannot track (a
    call of ``pytest.xfail``, a mark on a class, a module or a parameter).
    """
    marked: dict[str, ExpectedFailure] = {}
    other: list[str] = []
    for path in sorted((repo / "tests").rglob("test_*.py")):
        name = path.relative_to(repo).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        tracked: set[int] = set()

        def visit(node: ast.AST, prefix: str) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    visit(child, f"{prefix}::{child.name}")
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for decorator in child.decorator_list:
                        mark = decorator.func if isinstance(decorator, ast.Call) else decorator
                        if isinstance(mark, ast.Attribute) and mark.attr == "xfail":
                            tracked.add(id(mark))
                            keywords = (
                                {k.arg: k.value for k in decorator.keywords}
                                if isinstance(decorator, ast.Call)
                                else {}
                            )
                            strict = keywords.get("strict")
                            reason = keywords.get("reason")
                            marked[f"{prefix}::{child.name}"] = ExpectedFailure(
                                strict=isinstance(strict, ast.Constant) and strict.value is True,
                                reason=reason.value
                                if isinstance(reason, ast.Constant) and isinstance(reason.value, str)
                                else "",
                                form=tuple(_form_problems(decorator, child)),
                            )
                    visit(child, f"{prefix}::{child.name}")

        visit(tree, name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "xfail" and id(node) not in tracked:
                other.append(f"{name}:{node.lineno}")
    return marked, other


def defect_problems(entries: list[Entry], repo: Path = REPO) -> list[str]:
    """What breaks the rule 'a strict expected failure has an entry and the reverse'."""
    marked, other = expected_failures(repo)
    defects = {e.target: e for e in entries if e.kind == "defect"}
    problems = [
        f"{where}: xfail is allowed only as @pytest.mark.xfail(strict=True, reason=...) "
        "on a test function with a defect entry"
        for where in other
    ]
    for target, found in sorted(marked.items()):
        entry = defects.get(target)
        reason = found.reason
        if not found.strict:
            problems.append(f"{target}: an expected failure must be strict=True")
        problems.extend(f"{target}: {problem}" for problem in found.form)
        if entry is None:
            problems.append(
                f"{target}: expected failure without an entry: add "
                f"{expected_path('defect', target)}"
            )
        elif not reason.startswith(f"{XFAIL_REASON_PREFIX} ({entry.package})"):
            problems.append(
                f"{target}: the reason must start with "
                f"'{XFAIL_REASON_PREFIX} ({entry.package})'"
            )
    for target in sorted(set(defects) - set(marked)):
        problems.append(
            f"{target} is not an expected failure (repaired or removed): delete "
            f"{expected_path('defect', target)}"
        )
    return problems


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--package", choices=PACKAGES, help="list the entries of one package")
    parser.add_argument("--imports", action="store_true", help="print the import map")
    args = parser.parse_args(argv)
    entries = load()
    if args.imports:
        users: dict[str, list[str]] = {}
        for name, imported in import_map().items():
            for target in imported:
                users.setdefault(target, []).append(name)
        for target in sorted(users):
            print(f"{target}: imported by {len(users[target])}")
            for name in users[target]:
                print(f"    {name}")
        return 0
    if args.package:
        for entry in entries:
            if entry.package == args.package:
                print(f"{entry.kind:8} {entry.disposition:9} wave {entry.wave:2} {entry.target}")
        return 0
    kinds = {kind: sum(e.kind == kind for e in entries) for kind in KEYS}
    print(", ".join(f"{count} {kind} entries" for kind, count in kinds.items()))
    for package in PACKAGES:
        mine = [e for e in entries if e.package == package]
        if mine:
            parts = ", ".join(
                f"{sum(e.kind == kind for e in mine)} {kind}"
                for kind in KEYS
                if any(e.kind == kind for e in mine)
            )
            print(f"{package:22} wave {WAVES[package]:2} {len(mine):3}  ({parts})")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
