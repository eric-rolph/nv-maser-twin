"""The file listing that the documentation and hygiene scans are built on.

Before: the docs tests walked every directory except a fixed list of names,
so a virtual environment called ``env/`` (a name this repository's own
``.gitignore`` lists) made them fail on the README of a third-party package.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from ._repo_files import REPO, _git_files, _walk_files, repo_files

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _write(root: Path, name: str, text: str = "x\n") -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _tree_with_foreign_files(root: Path) -> None:
    """Our files next to an environment, a build directory and caches."""
    _write(root, "README.md")
    _write(root, "docs/guide.md")
    _write(root, ".github/PULL_REQUEST_TEMPLATE.md")
    _write(root, "src/pkg/module.py")
    # A virtual environment under a name no skip list would guess. Not all
    # of it is below site-packages: packages install documentation too.
    _write(root, "env311/pyvenv.cfg", "home = somewhere\n")
    _write(root, "env311/Lib/site-packages/somepkg/README.md", "[dead](docs/guide.md)\n")
    _write(root, "env311/Lib/site-packages/somepkg/code.py")
    _write(root, "env311/share/doc/somepkg/index.md")
    _write(root, "env311/Scripts/activate_this.py")


@needs_git
class TestInAGitCheckout:
    @staticmethod
    def _git(root: Path, *arguments: str) -> None:
        subprocess.run(["git", "-C", str(root), *arguments], check=True, capture_output=True)

    def test_gitignore_decides_what_is_not_ours(self, tmp_path):
        """The reviewer's case: ``env/`` holding a package's README."""
        _tree_with_foreign_files(tmp_path)
        _write(tmp_path, "env/Lib/site-packages/otherpkg/README.md", "[dead](nowhere.md)\n")
        _write(tmp_path, ".gitignore", "env/\nenv311/\n")
        self._git(tmp_path, "init", "--quiet")
        assert repo_files(tmp_path, ".md") == [
            ".github/PULL_REQUEST_TEMPLATE.md", "README.md", "docs/guide.md",
        ]
        assert repo_files(tmp_path, ".py", ".pyi") == ["src/pkg/module.py"]

    def test_new_files_count_before_they_are_added(self, tmp_path):
        """A contributor's new document is checked before the first `git add`."""
        _write(tmp_path, "docs/tracked.md")
        self._git(tmp_path, "init", "--quiet")
        self._git(tmp_path, "add", "docs/tracked.md")
        _write(tmp_path, "docs/new.md")
        assert repo_files(tmp_path, ".md") == ["docs/new.md", "docs/tracked.md"]

    def test_a_deleted_file_that_the_index_still_lists_is_left_out(self, tmp_path):
        _write(tmp_path, "docs/kept.md")
        _write(tmp_path, "docs/gone.md")
        self._git(tmp_path, "init", "--quiet")
        self._git(tmp_path, "add", ".")
        (tmp_path / "docs" / "gone.md").unlink()
        assert repo_files(tmp_path, ".md") == ["docs/kept.md"]

    def test_the_walk_would_find_every_tracked_file_here(self):
        """The fallback must not skip a directory that holds repository files.

        Tracked files only: they do not come and go while other tests run.
        """
        if _git_files(REPO) is None:
            pytest.skip("not a git checkout")
        tracked = subprocess.run(
            ["git", "-C", str(REPO), "ls-files", "-z"], capture_output=True, check=True
        ).stdout.decode("utf-8").split("\0")
        present = {name for name in tracked if name and (REPO / name).is_file()}
        assert len(present) > 100
        assert present <= set(_walk_files(REPO))


class TestWithoutGit:
    """An unpacked source archive has no ``.git``; the tree is walked."""

    def test_environments_builds_and_caches_are_skipped(self, tmp_path):
        _tree_with_foreign_files(tmp_path)
        _write(tmp_path, ".venv/Lib/site-packages/a/README.md")
        _write(tmp_path, "tools/site-packages/b/README.md")
        _write(tmp_path, "src/pkg.egg-info/notes.md")
        _write(tmp_path, "build/lib/pkg/README.md")
        _write(tmp_path, "src/pkg/__pycache__/leftover.md")
        assert _git_files(tmp_path) is None
        assert repo_files(tmp_path, ".md") == [
            ".github/PULL_REQUEST_TEMPLATE.md", "README.md", "docs/guide.md",
        ]
        assert repo_files(tmp_path, ".py") == ["src/pkg/module.py"]

    def test_no_suffix_lists_everything(self, tmp_path):
        _write(tmp_path, "a.txt")
        _write(tmp_path, "b/c.md")
        assert repo_files(tmp_path) == ["a.txt", "b/c.md"]


def test_this_repository_is_listed():
    names = repo_files()
    assert "pyproject.toml" in names and "tests/_repo_files.py" in names
    assert not [name for name in names if name.startswith((".venv/", ".git/"))]
