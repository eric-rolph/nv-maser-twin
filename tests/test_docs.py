"""Documentation checks: links resolve, named files exist, ADRs state a status.

Pure text checks on the repository's Markdown; no network access. External
(http, https, mailto) links are not followed.

Which files are checked is decided by tests/_repo_files.py (the repository's
own files, not those of an environment that happens to sit in the tree).
"""
from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pytest

from ._repo_files import repo_files

REPO = Path(__file__).resolve().parent.parent

LINK = re.compile(r"!?\[[^\]\[]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_PATH = (
    r"(?:docs|src|tests|scripts|config|benchmarks|notebooks|\.github)/[\w./-]+"
    r"\.(?:md|py|yaml|yml|toml|ipynb)"
)
_LINES = r"(?::\d+(?:-\d+)?)?"
REPO_PATH = re.compile(rf"`({_PATH}){_LINES}`")
# `path/to/file.py` (removed in 2.0), `old.py` (renamed to `new.py`)
MARKED_AS_GONE = re.compile(rf"`({_PATH}){_LINES}`\s*\((?:removed|renamed)\b", re.IGNORECASE)
RELEASED_SECTION = re.compile(r"^## \[\d")


def _documents(names: list[str]) -> list[str]:
    """The Markdown files that are read where they lie.

    A ``*.template.md`` file is the source of a document that is generated
    somewhere else; its relative links are those of the generated file.
    """
    return [name for name in names if not name.endswith(".template.md")]


def _markdown_files(root: Path = REPO) -> list[Path]:
    """The documents of the repository at *root* (not those of an environment)."""
    return [root / name for name in _documents(repo_files(root, ".md"))]


def _prose_lines(path: Path) -> list[tuple[int, str]]:
    """Lines outside fenced code blocks, with inline code removed."""
    lines = []
    fenced = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if not fenced:
            lines.append((number, line))
    return lines


def _anchor(heading: str) -> str:
    """GitHub's anchor for a heading: lower case, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"[`*_~]", "", heading.strip().lower())
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    found: set[str] = set()
    seen: dict[str, int] = {}
    for _, line in _prose_lines(path):
        heading = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if heading:
            anchor = _anchor(heading.group(1))
            count = seen.get(anchor, 0)
            seen[anchor] = count + 1
            found.add(anchor if count == 0 else f"{anchor}-{count}")
        found.update(re.findall(r'<a\s+(?:name|id)="([^"]+)"', line))
    return found


def _broken_links(root: Path) -> list[str]:
    """`file:line: target (reason)` for each relative link that leads nowhere."""
    broken = []
    for path in _markdown_files(root):
        for number, line in _prose_lines(path):
            for target in LINK.findall(re.sub(r"`[^`]*`", "", line)):
                if re.match(r"^[a-z][a-z0-9+.-]*:", target):
                    continue  # http:, https:, mailto:
                file_part, _, fragment = target.partition("#")
                destination = path if not file_part else (path.parent / file_part)
                where = f"{path.relative_to(root).as_posix()}:{number}"
                if not destination.exists():
                    broken.append(f"{where}: {target} (no such file)")
                elif fragment and destination.suffix == ".md":
                    if fragment.lower() not in _anchors(destination):
                        broken.append(f"{where}: {target} (no such heading)")
    return broken


def test_relative_links_and_anchors_resolve():
    """Five links pointed at files or headings that do not exist."""
    assert len(_markdown_files()) > 10, "expected the repository's Markdown files"
    broken = _broken_links(REPO)
    assert not broken, "broken links:\n" + "\n".join(broken)


def test_links_are_checked_in_our_documents_and_nowhere_else(tmp_path):
    """A package README inside a virtual environment failed the link check."""

    def write(name: str, text: str) -> None:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")

    write("README.md", "See [the guide](docs/guide.md) and [a ghost](docs/ghost.md).\n")
    write("docs/guide.md", "# Guide\n\n[up](../README.md), [here](#guide), [lost](#no-such-part)\n")
    # Not ours: an environment under a name of its own, and a template whose
    # links are those of the document generated from it.
    write("env311/pyvenv.cfg", "home = somewhere\n")
    write("env311/Lib/site-packages/somepkg/README.md", "[dead](docs/guide.md)\n")
    write("env311/share/doc/somepkg/index.md", "[dead](missing.md)\n")
    write("studies/basis/DESIGN.template.md", "[decision](../adr/ADR-001.md)\n")
    assert _broken_links(tmp_path) == [
        "README.md:1: docs/ghost.md (no such file)",
        "docs/guide.md:3: #no-such-part (no such heading)",
    ]


def _describes_this_tree(name: str) -> bool:
    """True for the documents whose paths are statements about this repository.

    Those are the Markdown files in the root and in ``.github/``, the guides
    directly under ``docs/``, and the ADRs. Reports, memos and study notes
    (``docs/audit/``, ``docs/research/``, ``docs/design-basis/``, anything
    outside ``docs/``) analyse the repository as it was on a date, or the
    hardware repository, or files that are still to be written: a path in
    one of them says nothing about what this tree holds today.
    """
    parts = name.split("/")
    if len(parts) == 1 or parts[0] == ".github":
        return True
    return parts[0] == "docs" and (len(parts) == 2 or parts[1] == "adr")


def _current_lines(name: str, text: str) -> list[tuple[int, str]]:
    """The numbered lines of a document that describe the repository as it is.

    Nothing of a report, memo or study note (see above). Of the changelog,
    everything before its released sections: those describe earlier versions,
    a file one of them names may have been removed since, and history is not
    rewritten to say so. Of any other document, every line.
    """
    if not _describes_this_tree(name):
        return []
    lines = list(enumerate(text.splitlines(), 1))
    if name == "CHANGELOG.md":
        for index, (_, line) in enumerate(lines):
            if RELEASED_SECTION.match(line):
                return lines[:index]
    return lines


def _missing_paths(
    name: str, text: str, exists: Callable[[str], bool]
) -> list[tuple[int, str]]:
    """(line, path) for each repository path *text* names that does not exist.

    A document may keep naming a file that is gone if it says so once, where
    it names it: the path followed by "(removed ...)" or "(renamed ...)".
    """
    lines = _current_lines(name, text)
    marked = {path for _, line in lines for path in MARKED_AS_GONE.findall(line)}
    return [
        (number, named)
        for number, line in lines
        for named in REPO_PATH.findall(line)
        if named not in marked and not exists(named)
    ]


def _named_paths(root: Path) -> tuple[int, list[str]]:
    """How many repository paths the documents at *root* name, and
    `file:line: path` for each one that does not exist there."""
    missing = []
    checked = 0
    for path in _markdown_files(root):
        name = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        checked += sum(len(REPO_PATH.findall(line)) for _, line in _current_lines(name, text))
        missing += [
            f"{name}:{number}: {named}"
            for number, named in _missing_paths(name, text, lambda p: (root / p).exists())
        ]
    return checked, missing


def test_repository_paths_named_in_the_docs_exist():
    """`docs/session_logs.md` and two module paths in an ADR never existed."""
    checked, missing = _named_paths(REPO)
    assert checked > 50, "expected to find the paths the docs name"
    assert not missing, (
        "the docs name files that do not exist. Correct the path, or mark it "
        "where it is named, `path` (removed) or `path` (renamed to ...):\n"
        + "\n".join(missing)
    )


def test_paths_are_checked_against_the_tree_the_documents_are_in(tmp_path):
    def write(name: str, text: str = "x\n") -> None:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")

    write("src/pkg/model.py")
    write("README.md", "The model is in `src/pkg/model.py`, the tests in `tests/test_model.py`.\n")
    write("docs/adr/ADR-001-model.md", "**Module**: `src/pkg/old.py` (removed)\n")
    write("docs/audit/2026-12-28/AUDIT.md", "Add `tests/conftest.py`.\n")
    # An environment's own documentation names files of its own.
    write("env311/pyvenv.cfg", "home = somewhere\n")
    write("env311/share/doc/somepkg/README.md", "See `docs/usage.md`.\n")
    assert _named_paths(tmp_path) == (3, ["README.md:1: tests/test_model.py"])


class TestWhichNamedPathsAreChecked:
    """The check must catch a wrong path without freezing the history.

    It pinned every path in every Markdown file, released changelog sections
    included, so removing or renaming a file meant rewriting what earlier
    releases had said about it.
    """

    @staticmethod
    def _missing(name: str, text: str, existing: tuple[str, ...] = ()) -> list[tuple[int, str]]:
        return _missing_paths(name, text, lambda path: path in existing)

    def test_a_path_that_does_not_exist_is_reported_with_its_line(self):
        text = "Intro\n\nSee `docs/guide.md` and `src/pkg/gone.py:12-14`.\n"
        assert self._missing("docs/a.md", text, existing=("docs/guide.md",)) == [
            (3, "src/pkg/gone.py")
        ]

    def test_a_path_marked_as_removed_is_accepted_wherever_that_document_names_it(self):
        text = (
            "**Module**: `src/pkg/gone.py`\n\n"
            "Status note: `src/pkg/gone.py` (removed in 2.0) was replaced.\n"
            "The class in `src/pkg/gone.py:40` did the work.\n"
        )
        assert self._missing("docs/adr/ADR-001-x.md", text) == []

    def test_a_renamed_path_is_accepted_and_its_new_name_is_checked(self):
        text = "`src/pkg/old.py` (renamed to `src/pkg/new.py`) holds the model.\n"
        assert self._missing("docs/a.md", text, existing=("src/pkg/new.py",)) == []
        assert self._missing("docs/a.md", text) == [(1, "src/pkg/new.py")]

    def test_the_mark_excuses_that_path_only(self):
        text = "`src/pkg/gone.py` (removed) and `src/pkg/typo.py` remain named.\n"
        assert self._missing("docs/a.md", text) == [(1, "src/pkg/typo.py")]

    def test_a_mark_in_one_document_does_not_excuse_another(self):
        marked = "`src/pkg/gone.py` (removed)\n"
        plain = "See `src/pkg/gone.py`.\n"
        assert self._missing("docs/a.md", marked) == []
        assert self._missing("docs/b.md", plain) == [(1, "src/pkg/gone.py")]

    def test_released_changelog_sections_are_history(self):
        text = (
            "# Changelog\n\n## [Unreleased]\n\n- Added `tests/test_new.py`.\n\n"
            "## [1.0.0] - 2026-11-27\n\n- Added `tests/test_old.py`.\n\n"
            "## [0.9.0] - 2026-03-14\n\n- Added `src/pkg/older.py`.\n"
        )
        assert self._missing("CHANGELOG.md", text) == [(5, "tests/test_new.py")]
        # The same text under another name is an ordinary document.
        assert len(self._missing("docs/notes.md", text)) == 3

    @pytest.mark.parametrize(
        "name",
        [
            "README.md", "CONTRIBUTING.md", ".github/PULL_REQUEST_TEMPLATE.md",
            "docs/ARCHITECTURE.md", "docs/adr/ADR-016-x.md",
        ],
    )
    def test_guides_and_decision_records_are_checked(self, name):
        assert self._missing(name, "See `src/pkg/gone.py`.\n") == [(1, "src/pkg/gone.py")]

    @pytest.mark.parametrize(
        "name",
        [
            "docs/audit/2026-12-28/AUDIT.md",  # recommends files that do not exist yet
            "docs/design-basis/research/gain_medium.md",  # names hardware-repository files
            "docs/design-basis/DESIGN_BASIS.md",
            "docs/research/landscape.md",
            "studies/design_basis/imaging/README.md",
        ],
    )
    def test_reports_memos_and_study_notes_are_not_statements_about_this_tree(self, name):
        text = "Add a seeded `tests/conftest.py`; remove the claim from `docs/SUBSYSTEMS.md`.\n"
        assert self._missing(name, text) == []

    def test_a_template_is_not_read_where_it_lies(self):
        """Its links are relative to the place the generated document goes."""
        names = ["README.md", "studies/design_basis/_chief/DESIGN_BASIS.template.md"]
        assert _documents(names) == ["README.md"]

    def test_this_repository_has_released_sections_that_are_skipped(self):
        """The exemption applies to the real changelog, not to a name that drifted."""
        text = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
        current = _current_lines("CHANGELOG.md", text)
        assert 0 < len(current) < len(text.splitlines())
        assert any(line.startswith("## [Unreleased]") for _, line in current)
        assert not any(RELEASED_SECTION.match(line) for _, line in current)


ADRS = sorted((REPO / "docs" / "adr").glob("ADR-*.md"))


@pytest.mark.parametrize("adr", ADRS, ids=lambda path: path.name[:7])
def test_every_adr_states_its_status_at_the_top(adr):
    head = "\n".join(adr.read_text(encoding="utf-8").splitlines()[:12])
    assert re.search(r"\*\*Status\*{0,2}:?\*{0,2}", head), f"{adr.name} has no Status line"


def test_adr_numbers_are_unique_and_contiguous():
    numbers = [int(path.name[4:7]) for path in ADRS]
    assert numbers == list(range(1, len(numbers) + 1))
