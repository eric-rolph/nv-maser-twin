"""Re-point every entry of the registry to the package and wave of the plan in force.

The entries were first written with the package keys of the first rebuild
plan. This script reads ``docs/design-basis/REBUILD_PLAN.md`` and rewrites,
in every entry file, the line ``package:`` and the line ``wave:`` after it:

* a module entry gets the package of the row of table 10.1 that covers its
  path;
* a section entry gets the package that removes the legacy sections of
  ``SimConfig`` (section 2.4 of the plan), and its note says so once;
* a defect entry gets the package of the row that covers its test file;
* every entry gets the wave of its package (headings of section 6).

Nothing else of an entry is touched. The script is idempotent::

    python tests/known_legacy/repoint.py --check    # exit 1 if an entry would change
    python tests/known_legacy/repoint.py            # rewrite

Run it again after a revision of the plan that moves a file to another
package or a package to another wave.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from tests.known_legacy import registry  # noqa: E402

ORPHAN_START = "The section itself stays, orphaned once its module is gone, until"
#: The sentence a section note ends with, whatever package and wave it names.
ORPHAN_PATTERN = re.compile(
    re.escape(ORPHAN_START) + r" twin-[a-z-]+ removes the legacy sections in wave \d+\."
)


def orphan_sentence(waves: dict[str, int]) -> str:
    """What happens to a legacy section, with the package and wave the plan in force gives."""
    package = registry.SECTIONS_PACKAGE
    return f"{ORPHAN_START} {package} removes the legacy sections in wave {waves[package]}."


def wanted_package(kind: str, target: str, owners: dict[str, str]) -> str:
    """The package of the plan for the target of an entry."""
    if kind == "section":
        return registry.SECTIONS_PACKAGE
    path = target.partition("::")[0]
    package = registry.plan_package_of(path, owners)
    if package is None:
        raise registry.RegistryError(f"{target}: no row of table 10.1 of the plan covers {path}")
    return package


def repointed(text: str, owners: dict[str, str], waves: dict[str, int]) -> str:
    """The text of one entry file with package, wave and (for a section) the orphan sentence."""
    doc = yaml.safe_load(text)
    package = wanted_package(doc["kind"], doc["target"], owners)
    if package not in waves:
        raise registry.RegistryError(f"{doc['target']}: {package} is not a twin package of the plan")
    text = re.sub(r"^wave:.*\n", "", text, flags=re.M)
    text, count = re.subn(
        r"^package:.*$", f"package: {package}\nwave: {waves[package]}", text, count=1, flags=re.M
    )
    if count != 1:
        raise registry.RegistryError(f"{doc['target']}: the entry has no line 'package:'")
    if doc["kind"] == "section":
        note = " ".join(str(doc["note"]).split())
        # the hand-over of the first plan, with the comma or semicolon that led to it
        note = re.sub(r"\s*[,;]?\s*then handed to twin-[a-z-]+, which removes the section\.?", ".", note)
        note = ORPHAN_PATTERN.sub("", note).strip()
        note = re.sub(r"\s*,\.$", ".", note)  # what an earlier run of this script left behind
        note = re.sub(r"\.\.$", ".", note)
        body = _wrap(f"{note} {orphan_sentence(waves)}")
        text = text[: text.index("note:")] + "note: >-\n" + body
    return text


def _wrap(sentence: str, width: int = 92) -> str:
    lines, line = [], " "
    for word in sentence.split():
        if len(line) + 1 + len(word) > width:
            lines.append(line)
            line = " "
        line += " " + word
    lines.append(line)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--check", action="store_true", help="change nothing; exit 1 if an entry would change")
    args = parser.parse_args(argv)
    owners, waves = registry.plan_dispositions(), registry.plan_packages()
    changed = []
    for name in registry.entry_files():
        path = HERE / name
        before = path.read_text(encoding="utf-8")
        after = repointed(before, owners, waves)
        if after != before:
            changed.append(name)
            if not args.check:
                path.write_text(after, encoding="utf-8", newline="\n")
    verb = "would change" if args.check else "changed"
    print(f"{len(changed)} of {len(registry.entry_files())} entries {verb}")
    for name in changed:
        print(f"    {name}")
    return 1 if (args.check and changed) else 0


if __name__ == "__main__":
    sys.exit(main())
