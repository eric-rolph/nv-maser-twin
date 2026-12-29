"""Repository hygiene checks that keep the test and tooling shell honest.

These tests read repository files only; they need no optional dependency and
give the same result on every platform.
"""
from __future__ import annotations

import ast
import fnmatch
import re
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from ._repo_files import repo_files

REPO = Path(__file__).resolve().parent.parent
# Where the repository's Python code lives, and so what ruff is pointed at.
# `studies/validation` holds the runners of the validation items (S01 to S26)
# and is linted; the rest of `studies/` is evidence kept as it was run.
PYTHON_DIRS = ("src", "tests", "scripts", "benchmarks", "studies/validation")
LINTED = " ".join(f"{name}/" for name in PYTHON_DIRS)


def _python_files() -> list[Path]:
    files: list[Path] = []
    for name in PYTHON_DIRS:
        files.extend(sorted((REPO / name).rglob("*.py")))
    assert files, "no Python files found; is REPO wrong?"
    return files


def _imports_through_src(path: Path) -> list[int]:
    """Line numbers where *path* imports ``src`` or ``src.<anything>``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level == 0 and (module == "src" or module.startswith("src.")):
                lines.append(node.lineno)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "src" or alias.name.startswith("src."):
                    lines.append(node.lineno)
    return lines


def test_package_is_never_imported_through_the_src_directory():
    """``from src.nv_maser ...`` loads a second copy of the whole package.

    It only works because pytest puts the repository root on ``sys.path``.
    The copy is named ``src.nv_maser``, so ``--cov=nv_maser`` refuses to trace
    every file it touches first (coverage caches that decision per file), and
    objects from the two copies do not pass each other's ``isinstance``.
    """
    offenders = {
        path.relative_to(REPO).as_posix(): lines
        for path in _python_files()
        if (lines := _imports_through_src(path))
    }
    assert not offenders, (
        "import the installed package (`from nv_maser ...`), not the src "
        f"directory: {offenders}"
    )


# ── One definition of each check: pyproject, CI, Makefile, pre-commit ────────

CI_WORKFLOW = REPO / ".github" / "workflows" / "ci.yml"


def _pyproject() -> dict:
    return tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))


def _workflow() -> dict:
    return yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))


def _job_commands(job: str) -> list[str]:
    """Every shell line one CI job runs, in order."""
    commands: list[str] = []
    for step in _workflow()["jobs"][job].get("steps", []):
        for line in str(step.get("run", "")).splitlines():
            if line.strip():
                commands.append(line.strip())
    return commands


def _ci_commands() -> list[str]:
    """Every shell line the CI workflow runs."""
    return [command for job in _workflow()["jobs"] for command in _job_commands(job)]


def _installs_the_package(command: str) -> bool:
    """True for `pip install .`, `pip install -e ".[extras]"` and the like."""
    return bool(re.search(r"""pip install\b.*\s["']?\.(\[[^\]]*\])?["']?(\s|$)""", command))


def _installs_torch(command: str) -> bool:
    """True for a pip line that names torch itself (not only the package)."""
    return "pip install" in command and bool(re.search(r"""[\s"']torch\b""", command))


def _under(name: str, directory: str) -> bool:
    """True when the file *name* lies in *directory* (both POSIX, repository-relative)."""
    return name.startswith(directory.rstrip("/") + "/")


def _neither_linted_nor_declared(
    names: list[str], linted: tuple[str, ...], declared: list[str]
) -> list[str]:
    """Python files that no lint command reaches and no one decided to leave out.

    *linted* are the directories the lint command names; *declared* are the
    entries of ``[tool.ruff] extend-exclude``. Both are directories at any
    depth: ``studies/validation`` is linted while ``studies/design_basis/``
    is left out on purpose, and a new directory under ``studies/`` is in
    neither list until somebody decides.
    """
    return [
        name
        for name in names
        if not any(_under(name, directory) for directory in (*linted, *declared))
    ]


def _lint_requirements() -> list[str]:
    return _pyproject()["project"]["optional-dependencies"]["lint"]


def _lint_pins() -> dict[str, str]:
    """Tool -> version for the requirements of the `lint` extra pinned with ==."""
    pins: dict[str, str] = {}
    for requirement in _lint_requirements():
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==(\d+(?:\.\d+)+)", requirement)
        if match:
            pins[match.group(1)] = match.group(2)
    return pins


def _make_recipes() -> dict[str, list[str]]:
    """Makefile target -> its recipe lines."""
    recipes: dict[str, list[str]] = {}
    target = None
    for line in (REPO / "Makefile").read_text(encoding="utf-8").splitlines():
        header = re.match(r"^([A-Za-z0-9_-]+):", line)
        if header:
            target = header.group(1)
            recipes[target] = []
        elif line.startswith("\t") and target is not None:
            recipes[target].append(line.strip())
    return recipes


def _requires_python_floor() -> tuple[int, int]:
    spec = _pyproject()["project"]["requires-python"]
    match = re.fullmatch(r">=\s*(\d+)\.(\d+)", spec)
    assert match, f"requires-python should be a plain lower bound, got {spec!r}"
    return int(match.group(1)), int(match.group(2))


def _ci_python_versions(*, required_only: bool) -> list[tuple[int, int]]:
    matrix = _workflow()["jobs"]["test"]["strategy"]["matrix"]
    versions = [str(v) for v in matrix["python-version"]]
    if not required_only:
        versions += [str(entry["python-version"]) for entry in matrix.get("include", [])]
    return sorted(tuple(int(part) for part in v.split(".")) for v in versions)  # type: ignore[misc]


class TestLintIsDefinedOnce:
    """CI ran `--select E,F,W --ignore E501` while pyproject selects E,F,W,I.

    `make lint` therefore failed on a branch that CI called clean.
    """

    def test_no_command_overrides_the_rules_in_pyproject(self):
        places = {
            "Makefile": (REPO / "Makefile").read_text(encoding="utf-8"),
            "ci.yml": CI_WORKFLOW.read_text(encoding="utf-8"),
            "CONTRIBUTING.md": (REPO / "CONTRIBUTING.md").read_text(encoding="utf-8"),
            "PULL_REQUEST_TEMPLATE.md": (
                REPO / ".github" / "PULL_REQUEST_TEMPLATE.md"
            ).read_text(encoding="utf-8"),
        }
        offenders = [
            f"{name}: {line.strip()}"
            for name, text in places.items()
            for line in text.splitlines()
            if re.search(r"ruff check\b.*--(select|ignore|extend-select)\b", line)
        ]
        assert not offenders, "ruff rules belong in pyproject.toml only:\n" + "\n".join(offenders)

    def test_ci_runs_the_makefile_lint_command(self):
        (recipe,) = _make_recipes()["lint"]
        assert recipe in _ci_commands()
        assert recipe.endswith(f"ruff check {LINTED}")

    def test_pre_commit_lints_the_directories_ci_lints(self):
        """The hook ran on every Python file, CI on three directories.

        `pre-commit run --all-files`, which the hook file itself recommends,
        therefore rewrote a benchmark script that CI accepted.
        """
        hooks = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
        (ruff_repo,) = [r for r in hooks["repos"] if "ruff-pre-commit" in r["repo"]]
        (hook,) = [h for h in ruff_repo["hooks"] if h["id"] == "ruff-check"]
        assert hook.get("files") == "^(" + "|".join(PYTHON_DIRS) + ")/"
        (fix_recipe,) = _make_recipes()["format"]
        assert fix_recipe.endswith(f"ruff check --fix {LINTED}")
        for name in ("CONTRIBUTING.md", ".github/PULL_REQUEST_TEMPLATE.md"):
            text = (REPO / name).read_text(encoding="utf-8")
            assert f"ruff check {LINTED}" in text, f"{name} shows another lint command"

    def test_all_python_code_is_linted_or_left_out_on_purpose(self):
        """A Python file outside the lint command's directories is linted by
        neither CI nor the hook. That has to be a decision, written down in
        `[tool.ruff] extend-exclude`, not an accident."""
        declared = _pyproject()["tool"]["ruff"].get("extend-exclude", [])
        assert all(re.fullmatch(r"([\w.-]+/)+", entry) for entry in declared), (
            f"name directories as 'name/' or 'name/sub/': {declared}"
        )
        overlap = [
            (entry, linted)
            for entry in declared
            for linted in PYTHON_DIRS
            if _under(linted + "/x", entry) or _under(entry + "x", linted)
        ]
        assert not overlap, f"a directory is both linted and left out: {overlap}"
        stray = _neither_linted_nor_declared(
            repo_files(REPO, ".py", ".pyi"), PYTHON_DIRS, declared
        )
        assert not stray, (
            "add the directory to the lint command (Makefile, CI, pre-commit, "
            "CONTRIBUTING, PYTHON_DIRS here) or to [tool.ruff] extend-exclude "
            f"in pyproject.toml: {stray}"
        )

    def test_the_rule_for_python_outside_the_linted_directories(self):
        names = [
            "src/nv_maser/main.py", "tests/test_x.py", "studies/design_basis/a/run.py",
            "studies/validation/S01_x/run.py", "studies/new_topic/run.py",
            "tools/cloud/runner.py", "notes/scratch.py", "conftest.py",
            "src/nv_maser/tools/inner.py", "studies/validation_old/run.py",
        ]
        declared = ["studies/design_basis/", "tools/"]
        stray = _neither_linted_nor_declared(names, PYTHON_DIRS, declared)
        assert stray == [
            "studies/new_topic/run.py", "notes/scratch.py", "conftest.py",
            "studies/validation_old/run.py",
        ]
        assert _neither_linted_nor_declared(names, PYTHON_DIRS, []) == [
            "studies/design_basis/a/run.py", "studies/new_topic/run.py",
            "tools/cloud/runner.py", "notes/scratch.py", "conftest.py",
            "studies/validation_old/run.py",
        ]

    def test_the_validation_runners_are_linted_and_the_other_studies_are_not(self):
        """`studies/` as a whole was left out, runners of validation items included.

        ruff applies `extend-exclude` to every file the pre-commit hook hands
        it, so an entry `studies/` would silently drop `studies/validation`
        from the hook while CI lints it. The entry therefore names the part
        that stays unlinted.
        """
        declared = _pyproject()["tool"]["ruff"]["extend-exclude"]
        assert "studies/validation" in PYTHON_DIRS
        assert "studies/" not in declared
        assert {"studies/design_basis/", "tools/"} <= set(declared)

    def test_no_hook_rewrites_files_that_ci_accepts(self):
        """trailing-whitespace and end-of-file-fixer ran on every file; CI checks neither.

        A full run would have rewritten 36 files of this tree, and the first
        hook strips the two trailing spaces that end a line in the header of
        most ADRs, which Markdown then joins into one paragraph. ruff's W
        rules already hold Python files to both in CI and in the hook.
        """
        hooks = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
        hook_ids = {hook["id"] for repo in hooks["repos"] for hook in repo["hooks"]}
        fixers = {"trailing-whitespace", "end-of-file-fixer", "mixed-line-ending"}
        assert not hook_ids & fixers
        assert {"W"} <= set(_pyproject()["tool"]["ruff"]["lint"]["select"])

    def test_pyproject_selects_import_sorting(self):
        assert "I" in _pyproject()["tool"]["ruff"]["lint"]["select"]

    def test_one_ruff_version_everywhere(self):
        """pre-commit pinned ruff v0.4.4 while CI installed whatever was newest."""
        version = _lint_pins()["ruff"]
        assert re.fullmatch(r"\d+\.\d+\.\d+", version), version

        hooks = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
        (ruff_repo,) = [r for r in hooks["repos"] if "ruff-pre-commit" in r["repo"]]
        assert ruff_repo["rev"] == f"v{version}"

    def test_the_type_checker_is_pinned_like_the_linter(self):
        """mypy was `>=1.13`, so "types are clean" could change between two runs.

        The lint job installs whatever the requirement allows on the day it runs.
        """
        unpinned = [r for r in _lint_requirements() if r.split("==")[0] not in _lint_pins()]
        assert not unpinned, f"pin with ==: {unpinned}"
        assert {"ruff", "mypy"} <= set(_lint_pins())

    def test_dependabot_moves_every_pinned_tool(self):
        """A pin that nothing updates goes stale; one it does not list is never moved."""
        config = yaml.safe_load(
            (REPO / ".github" / "dependabot.yml").read_text(encoding="utf-8")
        )
        (pip,) = [u for u in config["updates"] if u["package-ecosystem"] == "pip"]
        assert {rule["dependency-name"] for rule in pip["allow"]} == set(_lint_pins())

    def test_formatting_is_enforced_everywhere_or_nowhere(self):
        """A ruff-format hook that CI does not run rewrites files on first commit."""
        hooks = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
        hook_ids = {hook["id"] for repo in hooks["repos"] for hook in repo["hooks"]}
        ci_checks_format = any("ruff format" in command for command in _ci_commands())
        assert ("ruff-format" in hook_ids) == ci_checks_format


class TestChecksAreTheSameLocallyAndInCi:
    @pytest.mark.parametrize("target", ["lint", "typecheck", "test-cov"])
    def test_ci_runs_exactly_the_makefile_recipe(self, target):
        recipe = _make_recipes()[target]
        assert recipe, f"make {target} has no recipe"
        missing = [line for line in recipe if line not in _ci_commands()]
        assert not missing, f"CI does not run the `make {target}` command(s): {missing}"

    def test_coverage_gate_is_configured_once(self):
        """The CI flag sat 13 points under the measured figure, and two forms of
        --cov gave 12 % and 93 % for the same run."""
        coverage = _pyproject()["tool"]["coverage"]
        assert coverage["run"]["source_pkgs"] == ["nv_maser"]
        assert coverage["report"]["fail_under"] >= 90
        text = CI_WORKFLOW.read_text(encoding="utf-8") + (REPO / "Makefile").read_text(
            encoding="utf-8"
        )
        assert "--cov-fail-under" not in text
        assert not re.search(r"--cov=\S", text), "use bare --cov; the source is in pyproject"

    def test_ci_runs_on_a_schedule(self):
        """Lower-bound-only dependencies break without any commit."""
        triggers = _workflow().get("on", _workflow().get(True))  # YAML reads `on` as True
        assert "schedule" in triggers and triggers["schedule"][0]["cron"]

    def test_no_job_waits_for_another(self):
        """`needs: lint` skipped the test and image jobs whenever lint failed.

        The first run of the workflow would have shown one type error and no
        test result at all.
        """
        waiting = {
            name: job["needs"] for name, job in _workflow()["jobs"].items() if "needs" in job
        }
        assert not waiting, f"jobs that are skipped when another job fails: {waiting}"

    def test_every_job_installs_cpu_torch_before_the_package(self):
        """Each job downloaded 2.6 GB of CUDA wheels it never used.

        Checked job by job: a job that keeps its CPU line must not cover for
        one that lost it.
        """
        checked = []
        for job in _workflow()["jobs"]:
            commands = _job_commands(job)
            package = [n for n, c in enumerate(commands) if _installs_the_package(c)]
            if not package:
                continue
            torch = [n for n, c in enumerate(commands) if _installs_torch(c)]
            assert torch and torch[0] < package[0], (
                f"job {job!r} installs the package before CPU torch: {commands}"
            )
            checked.append(job)
        assert {"lint", "test"} <= set(checked), checked
        default_wheels = [
            c for c in _ci_commands()
            if _installs_torch(c) and "download.pytorch.org/whl/cpu" not in c
        ]
        assert not default_wheels, default_wheels

    def test_test_job_installs_the_extras_its_tests_need(self):
        """Without `onnx` the export tests skip and the run stays green."""
        (install,) = [c for c in _job_commands("test") if _installs_the_package(c)]
        extras = re.search(r"\.\[([^\]]+)\]", install)
        assert extras, install
        assert {"test", "api", "onnx"} <= set(extras.group(1).split(","))

    def test_actions_are_pinned_to_commits(self):
        for job in _workflow()["jobs"].values():
            for step in job.get("steps", []):
                uses = step.get("uses")
                if uses and not uses.startswith("./"):
                    assert re.search(r"@[0-9a-f]{40}$", uses), f"unpinned action: {uses}"


class TestSupportedPythonVersions:
    """CI tested end-of-life 3.10 and not 3.13, the version development uses."""

    def test_floor_is_tested_and_not_end_of_life(self):
        floor = _requires_python_floor()
        assert floor >= (3, 11), "Python 3.10 reached end of life in October 2026"
        assert _ci_python_versions(required_only=True)[0] == floor

    def test_classifiers_list_exactly_the_tested_versions(self):
        classifiers = _pyproject()["project"]["classifiers"]
        listed = sorted(
            tuple(int(part) for part in c.rsplit(" ", 1)[1].split("."))
            for c in classifiers
            if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", c)
        )
        assert listed == _ci_python_versions(required_only=True)

    def test_ci_tests_the_development_version(self):
        assert (3, 13) in _ci_python_versions(required_only=True)

    def test_tools_target_the_floor(self):
        floor = _requires_python_floor()
        tool = _pyproject()["tool"]
        assert tool["ruff"]["target-version"] == f"py{floor[0]}{floor[1]}"
        assert tool["mypy"]["python_version"] == f"{floor[0]}.{floor[1]}"

    def test_running_interpreter_is_supported(self):
        assert sys.version_info[:2] >= _requires_python_floor()

    def test_docker_image_uses_a_tested_version(self):
        dockerfile = (REPO / "Dockerfile").read_text(encoding="utf-8")
        tags = set(re.findall(r"^FROM python:(\d+)\.(\d+)-slim", dockerfile, re.M))
        assert len(tags) == 1, f"one Python version for every stage, got {tags}"
        (tag,) = tags
        assert (int(tag[0]), int(tag[1])) in _ci_python_versions(required_only=True)


class TestExtras:
    def test_every_extra_dependency_has_a_lower_bound_or_pin(self):
        extras = _pyproject()["project"]["optional-dependencies"]
        loose = [
            f"{extra}: {requirement}"
            for extra, requirements in extras.items()
            for requirement in requirements
            if not requirement.startswith("nv-maser-twin[")
            and not re.search(r"(>=|==|~=)", requirement)
        ]
        assert not loose, f"no lower bound: {loose}"

    def test_test_extra_holds_what_the_test_commands_need(self):
        """`pytest -n 4` needs pytest-xdist, which no extra declared."""
        test_extra = " ".join(_pyproject()["project"]["optional-dependencies"]["test"])
        for package in ("pytest", "pytest-cov", "pytest-xdist", "httpx"):
            assert re.search(rf"\b{package}\b", test_extra), package

    def test_dev_extra_still_installs_everything(self):
        """README documents `pip install -e ".[dev,api]"`."""
        dev = _pyproject()["project"]["optional-dependencies"]["dev"]
        (bundle,) = [r for r in dev if r.startswith("nv-maser-twin[")]
        for extra in ("test", "notebook", "lint"):
            assert extra in bundle


def test_numba_has_a_floor():
    """sigpy needs numba and declares no minimum version for it.

    On Python 3.12, uv met numpy 2.6, which the current numba does not
    allow, and walked numba back to 0.53.1 from 2021. uv disregards the
    upper bound of that release's Requires-Python (>=3.6,<3.10); it has no
    wheel for any supported Python and its source build refuses them, so a
    fresh install with uv failed. pip honours the bound and was not tried
    without the floor. With the floor, both pick an older numpy.
    """
    dependencies = _pyproject()["project"]["dependencies"]
    (numba,) = [d for d in dependencies if re.match(r"numba\b", d)]
    floor = re.fullmatch(r"numba>=(\d+)\.(\d+)(?:\.\d+)?", numba)
    assert floor, numba
    assert (int(floor.group(1)), int(floor.group(2))) >= (0, 61), numba


# ── Container ────────────────────────────────────────────────────────────────


class TestContainer:
    COMPOSE = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))
    DOCKERFILE = (REPO / "Dockerfile").read_text(encoding="utf-8")

    def _environment(self) -> dict[str, str]:
        environment = self.COMPOSE["services"]["api"]["environment"]
        if isinstance(environment, list):
            environment = dict(item.split("=", 1) for item in environment)
        return environment

    def test_compose_requires_the_api_key(self):
        """`${NV_MASER_API_KEY}` rendered as "" when unset; the server refuses an
        empty key at import and `restart: unless-stopped` looped forever."""
        value = self._environment()["NV_MASER_API_KEY"]
        assert re.fullmatch(r"\$\{NV_MASER_API_KEY:\?[^}]+\}", value), value

    def test_compose_has_no_obsolete_version_key(self):
        assert "version" not in self.COMPOSE

    def test_torch_is_installed_from_the_cpu_index_before_the_package(self):
        """The default Linux wheel pulls about 2.6 GB of CUDA libraries."""
        lines = [line.strip() for line in self.DOCKERFILE.splitlines()]
        cpu = [
            number
            for number, line in enumerate(lines)
            if "download.pytorch.org/whl/cpu" in line and "torch" in line
        ]
        package = [
            number
            for number, line in enumerate(lines)
            if re.search(r'pip install .*"\.\[api\]"', line)
        ]
        assert cpu and package, "expected a CPU torch install and a package install"
        assert cpu[0] < package[0]

    def test_package_is_installed_not_linked(self):
        """An editable install points into a builder stage that is thrown away."""
        assert not re.search(r"pip install[^\n]*\s-e\s", self.DOCKERFILE)

    def test_image_runs_as_a_non_root_user(self):
        assert re.search(r"^USER (?!root)\w+", self.DOCKERFILE, re.M)

    def test_build_context_holds_every_file_the_dockerfile_copies(self):
        """.dockerignore excluded *.md while the package metadata reads README.md."""
        patterns = [
            line.strip()
            for line in (REPO / ".dockerignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]

        def ignored(name: str) -> bool:
            result = False
            for pattern in patterns:
                negated = pattern.startswith("!")
                glob = pattern.lstrip("!").rstrip("/")
                if fnmatch.fnmatch(name, glob) or name.split("/")[0] == glob:
                    result = not negated
            return result

        copied = []
        for line in self.DOCKERFILE.splitlines():
            if line.startswith("COPY ") and "--from=" not in line:
                copied.extend(part.rstrip("/") for part in line.split()[1:-1])
        assert copied, "expected COPY instructions from the build context"
        missing = [name for name in copied if not (REPO / name).exists()]
        excluded = [name for name in copied if ignored(name)]
        assert not missing and not excluded, f"missing={missing} ignored={excluded}"

    def test_read_only_service_can_write_its_caches(self):
        """`import sigpy` compiles numba functions with cache=True.

        With the root file system read-only numba finds no place for the cache
        and raises RuntimeError("cannot cache function ... no locator
        available"), so the server never starts. The image must send that
        cache, and matplotlib's config directory, to a tmpfs mount.
        """
        service = self.COMPOSE["services"]["api"]
        assert service["read_only"] is True
        mounts = service["tmpfs"]
        env = dict(re.findall(r"^ENV (\w+)=(\S+)$", self.DOCKERFILE, re.M))
        for name in ("NUMBA_CACHE_DIR", "MPLCONFIGDIR"):
            assert name in env, f"the Dockerfile does not set {name}"
            assert any(env[name].startswith(f"{mount}/") for mount in mounts), (
                f"{name}={env[name]} is not on a writable mount {mounts}"
            )

    def test_compose_and_ci_use_the_same_image_tag(self):
        image = self.COMPOSE["services"]["api"]["image"]
        assert f"IMAGE: {image}" in CI_WORKFLOW.read_text(encoding="utf-8")

    def test_ci_builds_and_probes_the_image(self):
        commands = "\n".join(_ci_commands())
        assert "docker build" in commands
        assert "docker compose" in commands
        assert "/health" in commands and "/shim" in commands


def test_gitattributes_pins_lf():
    text = (REPO / ".gitattributes").read_text(encoding="utf-8")
    assert re.search(r"^\* text=auto eol=lf$", text, re.M)
    for suffix in ("png", "npz", "stl", "step", "pdf", "onnx", "pt"):
        assert re.search(rf"^\*\.{suffix}\s+binary$", text, re.M), suffix


def test_generated_and_edited_text_files_have_lf_endings():
    """The same bytes on every platform, whatever git's autocrlf says."""
    names = [
        "pyproject.toml", "Makefile", "Dockerfile", "docker-compose.yml", ".dockerignore",
        ".pre-commit-config.yaml", ".github/workflows/ci.yml", "config/default.yaml",
        "CHANGELOG.md", "CONTRIBUTING.md",
        # The package copy of the design basis and what the records are built from.
        "src/nv_maser/basis/design_basis.yaml", "docs/design-basis/design_basis.yaml",
        "studies/validation/owners.yaml", "studies/validation/S22_chief_checks/results.json",
        "studies/validation/S23_regression/results.json",
    ]
    crlf = [name for name in names if b"\r\n" in (REPO / name).read_bytes()]
    assert not crlf, f"CRLF line endings in: {crlf}"
