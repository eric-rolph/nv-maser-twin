"""The repository's own files, for the tests that scan the tree.

A scan must see what belongs to the repository and nothing else. Walking the
directory and skipping a list of names is not enough: a virtual environment
may have any name (``env/``, ``venv311/``), and the Markdown and Python files
of its third-party packages are then checked as if they were ours.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Used only where git cannot answer (an unpacked source archive).
_NEVER_OURS = {
    ".git", ".venv", "venv", "node_modules", "site-packages", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".nox", "htmlcov",
    "build", "dist",
}


def _git_files(root: Path) -> list[str] | None:
    """Tracked files plus new files git does not ignore; None without git."""
    if not (root / ".git").exists():  # a directory, or a file in a worktree
        return None
    try:
        listing = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others",
             "--exclude-standard"],
            capture_output=True,
            check=True,
            timeout=120,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return [name for name in listing.decode("utf-8").split("\0") if name]


def _walk_files(root: Path) -> list[str]:
    """Every file below *root* outside tool, build and environment directories."""
    names: list[str] = []
    for directory, subdirectories, files in os.walk(root):
        here = Path(directory)
        subdirectories[:] = [
            name
            for name in subdirectories
            if name not in _NEVER_OURS
            and not name.endswith(".egg-info")
            # A virtual environment, whatever it is called.
            and not (here / name / "pyvenv.cfg").is_file()
        ]
        names.extend((here / name).relative_to(root).as_posix() for name in files)
    return names


def repo_files(root: Path = REPO, *suffixes: str) -> list[str]:
    """Sorted POSIX paths, relative to *root*, of the repository's files.

    In a git checkout these are the tracked files and the new files that git
    does not ignore, so ``.gitignore`` decides what is not ours. Elsewhere the
    tree is walked. With *suffixes*, only files whose name ends in one of them.
    """
    names = _git_files(root)
    if names is None:
        names = _walk_files(root)
    return sorted(
        name
        for name in names
        if (not suffixes or name.endswith(suffixes))
        and (root / name).is_file()  # the index still lists a deleted file
    )
