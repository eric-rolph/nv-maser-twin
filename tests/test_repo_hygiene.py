"""Repository hygiene checks that keep the test and tooling shell honest.

These tests read repository files only; they need no optional dependency and
give the same result on every platform.
"""
from __future__ import annotations

import ast
import fnmatch
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
PYTHON_DIRS = ("src", "tests", "scripts", "benchmarks")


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

def test_gitattributes_pins_lf():
    text = (REPO / ".gitattributes").read_text(encoding="utf-8")
    assert re.search(r"^\* text=auto eol=lf$", text, re.M)
    for suffix in ("png", "npz", "stl", "step", "pdf", "onnx", "pt"):
        assert re.search(rf"^\*\.{suffix}\s+binary$", text, re.M), suffix
