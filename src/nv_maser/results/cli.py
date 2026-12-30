"""Command line of the validation records (also behind ``studies/validation/collect.py``)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from ..basis import BasisError
from . import manifest as _manifest
from .checker import Problem, Study, check, find_runner
from .record import BASIS_RELATIVE_PATH, ResultsError, repo_root


def tolerant_output() -> None:
    """Let the console escape what it cannot encode instead of ending the command.

    The text of a record (a title with an ohm sign) is not always in the code
    page of a Windows console; the exit code of the crash was that of
    "problems found".
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")


def study_lines(studies: Sequence[Study], legacy: bool = False) -> list[str]:
    """One line per record: its verdict as the checker and the manifest give it.

    With *legacy*, the line of the first collector: the ``status`` field of
    the record, which is "pass" also for a record that judges nothing.
    """
    lines = []
    for study in studies:
        if not study.data:
            lines.append(f"{study.item:4s} {'unreadable':28s} {study.path}")
            continue
        rows = study.data["requirements"]
        status = study.data["status"] + (" (quick run)" if study.data["quick"] else "")
        lines.append(
            f"{study.item:4s} {status if legacy else study.verdict:28s} checks {len(study.data['validation']):2d}  "
            f"requirements {len(rows):2d} (met {sum(r['passed'] is True for r in rows)}, "
            f"not met {sum(r['passed'] is False for r in rows)})  {study.data['title']}"
        )
    return lines


def report(studies: Sequence[Study], problems: Sequence[Problem], missing: int | None = None) -> list[str]:
    """The report of the first collector (``studies/validation/collect.py``), line for line."""
    lines = study_lines(studies, legacy=True)
    tail = "" if missing is None else f", {missing} simulations without results"
    lines.append(f"{len(studies)} studies, {len(problems)} open problems{tail}")
    lines.extend(f"  - {problem}" for problem in problems)
    return lines


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def detail_lines(study: Study) -> list[str]:
    """Every row of one record: what `check ITEM` shows."""
    lines = []
    for row in study.data.get("validation", []):
        mark = "ok  " if row["passed"] else "FAIL"
        # A value that is not finite is stored as null, and so is its error.
        error = f"error {row['error']:.3g}" if _number(row["error"]) else "no finite error"
        tolerance = f"{row['tolerance']:.3g}" if _number(row["tolerance"]) else str(row["tolerance"])
        lines.append(f"    {mark} solver check: {row['name']}: {error} (tolerance {tolerance})")
    for row in study.data.get("requirements", []):
        mark = {True: "ok  ", False: "FAIL", None: "info"}[row["passed"]]
        limit = "" if row["comparison"] == "info" else f" ({row['comparison']} {row['limit']})"
        waived = "  [waived]" if row["passed"] is False and row["id"] in study.waivers else ""
        lines.append(f"    {mark} {row['id']}: {row['quantity']} = {row['value']} {row['unit']}{limit}{waived}")
    return lines


def _run(root: Path, item: str, quick: bool, extra: Sequence[str]) -> int:
    runner = find_runner(root, item)
    command = [sys.executable, str(runner), *(["--quick"] if quick else []), *extra]
    print("running", " ".join(["python", runner.relative_to(root).as_posix(), *command[2:]]), flush=True)
    done = subprocess.run(command, cwd=root, check=False)
    if done.returncode != 0:
        print(f"{item}: the runner exited with code {done.returncode}")
        return done.returncode
    return _check(root, [item], verbose=False, allow_quick=quick)


def _check(root: Path, items: Sequence[str], verbose: bool, allow_quick: bool = False) -> int:
    studies, problems = check(root, set(items) if items else None)
    if allow_quick:
        problems = [problem for problem in problems if problem.kind != "quick run"]
    for study in studies:
        print(study_lines([study])[0])
        if verbose:
            print("\n".join(detail_lines(study)))
    print(f"{len(studies)} studies, {len(problems)} open problems")
    for problem in problems:
        print(f"  - {problem}")
    return 1 if problems else 0


def _build(root: Path, write: bool) -> int:
    built = _manifest.build(root)
    if write:
        for path in _manifest.write(root, built):
            print("wrote", path.relative_to(root).as_posix())
    else:
        print(_manifest.table(built), end="")
    return 0


def _verify(root: Path) -> int:
    lines, wrong = _manifest.verify(root)
    print("\n".join(lines))
    if wrong:
        print(f"{len(wrong)} problem(s):")
        for text in wrong:
            print(f"  - {text}")
        return 1
    print("the manifest is consistent; open items are listed with their owners")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nv_maser.results",
        description="Records of the validation items of the design basis.",
    )
    parser.add_argument("--root", type=Path, help="root of the source tree (default: found from here)")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the study of one item, then check its record")
    run.add_argument("item")
    run.add_argument("--quick", action="store_true", help="the short run; its record does not count")
    run.add_argument("extra", nargs=argparse.REMAINDER, help="further arguments for the runner")
    checker = commands.add_parser("check", help="exit 1 unless every record is current and sound")
    checker.add_argument("items", nargs="*", help="items to check (default: every record)")
    build = commands.add_parser("build", help="the manifest over all items and requirements")
    build.add_argument("--write", action="store_true", help="write MANIFEST.json and RESULTS.md")
    commands.add_parser("verify", help="coverage of items and requirements; who owns what is open")
    args = parser.parse_args(argv)
    tolerant_output()
    try:
        root = args.root.resolve() if args.root else repo_root()
        if not (root / BASIS_RELATIVE_PATH).is_file():
            raise ResultsError(f"{root} is not a source tree: it has no {BASIS_RELATIVE_PATH}")
        if args.command == "run":
            # Everything after the item goes to the runner; --quick may stand on either side.
            extra = [a for a in args.extra if a not in ("--", "--quick")]
            return _run(root, args.item, args.quick or "--quick" in args.extra, extra)
        if args.command == "check":
            return _check(root, args.items, verbose=bool(args.items))
        if args.command == "build":
            return _build(root, args.write)
        return _verify(root)
    except (ResultsError, BasisError) as exc:
        print(f"nv_maser.results: {exc}")
        return 1
