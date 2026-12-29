"""Documentation checks: links resolve, named files exist, ADRs state a status.

Pure text checks on the repository's Markdown; no network access. External
(http, https, mailto) links are not followed.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", ".pytest_cache", "build", "dist"}

LINK = re.compile(r"!?\[[^\]\[]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
REPO_PATH = re.compile(
    r"`((?:docs|src|tests|scripts|config|benchmarks|notebooks|\.github)/[\w./-]+"
    r"\.(?:md|py|yaml|yml|toml|ipynb))(?::\d+(?:-\d+)?)?`"
)


def _markdown_files() -> list[Path]:
    files = [
        path
        for path in sorted(REPO.rglob("*.md"))
        if not SKIP_DIRS.intersection(path.relative_to(REPO).parts)
        and not any(part.endswith(".egg-info") for part in path.parts)
    ]
    assert len(files) > 10, "expected the repository's Markdown files"
    return files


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


def test_relative_links_and_anchors_resolve():
    """Five links pointed at files or headings that do not exist."""
    broken = []
    for path in _markdown_files():
        for number, line in _prose_lines(path):
            for target in LINK.findall(re.sub(r"`[^`]*`", "", line)):
                if re.match(r"^[a-z][a-z0-9+.-]*:", target):
                    continue  # http:, https:, mailto:
                file_part, _, fragment = target.partition("#")
                destination = path if not file_part else (path.parent / file_part)
                where = f"{path.relative_to(REPO).as_posix()}:{number}"
                if not destination.exists():
                    broken.append(f"{where}: {target} (no such file)")
                elif fragment and destination.suffix == ".md":
                    if fragment.lower() not in _anchors(destination):
                        broken.append(f"{where}: {target} (no such heading)")
    assert not broken, "broken links:\n" + "\n".join(broken)


def test_repository_paths_named_in_the_docs_exist():
    """`docs/session_logs.md` and two module paths in an ADR never existed."""
    missing = []
    for path in _markdown_files():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for named in REPO_PATH.findall(line):
                if not (REPO / named).exists():
                    missing.append(f"{path.relative_to(REPO).as_posix()}:{number}: {named}")
    assert not missing, "the docs name files that do not exist:\n" + "\n".join(missing)


ADRS = sorted((REPO / "docs" / "adr").glob("ADR-*.md"))


@pytest.mark.parametrize("adr", ADRS, ids=lambda path: path.name[:7])
def test_every_adr_states_its_status_at_the_top(adr):
    head = "\n".join(adr.read_text(encoding="utf-8").splitlines()[:12])
    assert re.search(r"\*\*Status\*{0,2}:?\*{0,2}", head), f"{adr.name} has no Status line"


def test_adr_numbers_are_unique_and_contiguous():
    numbers = [int(path.name[4:7]) for path in ADRS]
    assert numbers == list(range(1, len(numbers) + 1))
