"""Repository hygiene checks that keep the test and tooling shell honest.

These tests read repository files only; they need no optional dependency and
give the same result on every platform.
"""
from __future__ import annotations

import ast
from pathlib import Path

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
