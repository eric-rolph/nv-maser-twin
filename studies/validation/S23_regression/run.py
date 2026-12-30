"""S23 - the regression suite of the twin: what is pinned, what is open, and who owns it.

The design basis asks that every headline number is held by a test with a tolerance, and that the
suite has regression power: a pinned number that moves by 5 % turns a test red (REQ-TWN-008).  The
mechanism is ``tests/_pins.py``; every work package declares its pins in its own test folder.

This runner
  1  checks the harness on made-up quantities (a change inside the tolerance passes, one of 5 % is
     caught, a pin on zero is reported as having no power);
  2  imports every test module that declares a pin, computes every pinned quantity, and counts the
     pins that fail and the +5 % mutants that survive;
  3  runs the tests of the design-basis loader, the records and the pins (``tests/basis``,
     ``tests/results``) and takes their counts.  The tests of the committed records are left out:
     they judge this very record, and a record that reports on its own judges can never recover
     once it is unsound;
  4  writes, for each requirement the basis gives to S23, the pins that name it and whether its
     owner has declared it complete (``requirements.yaml`` beside this file).  A requirement that
     is not complete is recorded and not judged.

What the pins are computed from is an input of the record: the harness, every test module that
declares a pin, every file a pin reads (``reads=``) and, through the record itself, every module
of ``src/`` those test modules import.  When one of them changes, the record is stale.

    python studies/validation/S23_regression/run.py            about four minutes; there is no shorter run

Nothing here was built or measured.
"""
from __future__ import annotations

import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vp import ROOT, Record, basis  # noqa: E402

sys.path.insert(0, str(ROOT))
from tests import _pins  # noqa: E402

ITEM = "S23"
TEST_FOLDERS = ("tests/basis", "tests/results")
#: The tests that judge the committed records, this one included: not part of what it reports.
TESTS_OF_THE_RECORDS = "tests/results/test_committed_records.py"
#: The harness: the mechanism of the pins and the finder of the modules that declare them.
HARNESS_FILES = ("tests/_pins.py", "tests/_repo_files.py")


def harness_checks(rec: Record) -> None:
    """The harness against cases whose answer is known."""
    def made(**arguments) -> _pins.Pin:
        values = dict(name="check.quantity", requirement=("REQ-TWN-008",), compute=lambda: 0.0,
                      rel=0.01, expected=100.0, source="made up")
        values.update(arguments)
        return _pins.Pin(**values)

    cases = {
        "a change of 0.9 % passes a pin of 1 %": float(made().holds(100.9)),
        "a change of 1.1 % fails a pin of 1 %": float(not made().holds(101.1)),
        "a +5 % mutant is caught by a pin of 1 %": float(made().surviving_mutants(100.0) == []),
        "a +5 % mutant survives a pin of 5 % and is reported": float(made(rel=0.05).surviving_mutants(100.0) == ["all"]),
        "a pin on zero is reported as having no power": float(made(expected=0.0, rel=None, abs=1e-9).surviving_mutants(0.0) == ["all"]),
        "one entry of a list at zero is reported": float(made(expected=(5.0, 0.0), abs=1e-9).surviving_mutants((5.0, 0.0)) == ["[1]"]),
    }
    for name, outcome in cases.items():
        rec.validate(f"harness: {name}", value=outcome, expected=1.0, tolerance=0, relative=False,
                     reference="tests/_pins.py on a made-up quantity")


def pytest_command() -> list[str]:
    return [sys.executable, "-m", "pytest", *TEST_FOLDERS, f"--ignore={TESTS_OF_THE_RECORDS}", "-q",
            "-p", "no:cacheprovider", "-o", "addopts="]


def run_tests() -> dict:
    """Run the tests of the loader, the records and the pins; return the counts pytest prints."""
    done = subprocess.run(
        pytest_command(), cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    summary = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""
    counts = {word: int(number) for number, word in re.findall(r"(\d+) (passed|failed|skipped|error|errors)", summary)}
    return dict(exit_code=done.returncode, passed=counts.get("passed", 0), skipped=counts.get("skipped", 0),
                failed=counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0),
                summary=re.sub(r" in [\d.]+s.*$", "", summary))


def register_inputs(rec: Record, root: Path, pins: list[dict]) -> None:
    """Name everything the pinned quantities are computed from as an input file of the record."""
    names = set(HARNESS_FILES)
    for row in pins:
        names.add(row["module"].replace(".", "/") + ".py")
        names.update(row["reads"])
    for name in sorted(names):
        rec.input_file(root / name)


def requirement_rows(rec: Record, requirements: list[str], plan: dict, pins: list[dict]) -> dict:
    """One row or two for each requirement of the item; returns the table of their state.

    A requirement its owner has declared complete is judged: at least one pin names it, and none
    of those fails or lets a +5 % mutant survive.  Any other is recorded and not judged.
    """
    table = {}
    for requirement in requirements:
        entry = plan.get(requirement)
        if entry is None:
            rec.require(requirement, "requirement of S23 without an entry in requirements.yaml", value=1, unit="count",
                        limit=0, comparison="<=")
            continue
        own = [row for row in pins if requirement in row["requirement"]]
        bad = [row["name"] for row in own if row["failures"] or row["surviving_mutants"]]
        state = "complete" if entry["complete"] else ("pinned in part" if own else "open")
        table[requirement] = dict(owner=entry["owner"], state=state, pins=[row["name"] for row in own],
                                  open=" ".join(str(entry.get("open", "")).split()))
        if entry["complete"]:
            rec.require(requirement, "pins that name this requirement (declared complete by its owner)", value=len(own),
                        unit="count", limit=1, comparison=">=", note=f"owner {entry['owner']}")
            rec.require(requirement, "of those, pins that fail or let a +5 % mutant survive", value=len(bad), unit="count",
                        limit=0, comparison="<=", note=f"owner {entry['owner']}")
        else:
            rec.require(requirement, "pins that name this requirement", value=len(own), unit="count",
                        note=f"not judged: {state}; owner {entry['owner']}; {table[requirement]['open']}")
    return table


def main() -> int:
    b = basis()
    rec = Record(ITEM, "Twin regression suite: pinned numbers, pin power, loader and record tests",
                 __file__, package="twin-basis")
    rec.solver("pytest with the pin harness tests/_pins.py", f"pytest {metadata.version('pytest')}")
    rec.input_file(HERE / "requirements.yaml")
    plan = yaml.safe_load((HERE / "requirements.yaml").read_text(encoding="utf-8"))

    harness_checks(rec)

    registry = _pins.load_all(ROOT)
    rows = _pins.evaluate(registry)
    register_inputs(rec, ROOT, rows)
    failing = [row["name"] for row in rows if row["failures"]]
    surviving = [row["name"] for row in rows if row["surviving_mutants"]]
    rec.validate(f"pins that do not hold, of {len(rows)}", value=len(failing), expected=0, tolerance=0, relative=False,
                 reference="every pinned quantity computed once")
    rec.validate(f"+5 % mutants that survive, over {len(rows)} pins", value=len(surviving), expected=0, tolerance=0,
                 relative=False, reference="the pin-power meta-test (REQ-TWN-008)")
    tests = run_tests()
    rec.validate(f"tests of loader, records and pins that fail ({' '.join(TEST_FOLDERS)}, without "
                 f"{TESTS_OF_THE_RECORDS})", value=tests["failed"],
                 expected=0, tolerance=0, relative=False, reference="pytest")
    rec.validate("the same test run ends with exit code 0", value=tests["exit_code"], expected=0, tolerance=0,
                 relative=False, reference="pytest")

    named_keys = sorted({key for row in b["requirements"].values() for key in row["keys"]})
    pinned_keys = sorted({row["basis_key"] for row in rows if row["basis_key"]})
    rec.input("pin registry", f"{len(rows)} pins in {len({row['module'] for row in rows})} test modules",
              source="tests/**/test_*.py that use @pin")
    rec.output("pins", [{k: row[k] for k in ("name", "requirement", "basis_key", "index", "source", "module", "reads", "rel", "abs")}
                        for row in rows])
    rec.output("pins_failing", failing)
    rec.output("pins_with_surviving_mutants", surviving)
    rec.output("tests", tests)
    rec.output("basis_keys_named_by_requirements", len(named_keys))
    rec.output("basis_keys_with_a_pin", pinned_keys)

    # ── one row per requirement of S23 ───────────────────────────────────────
    table = requirement_rows(rec, list(b["validation"][ITEM]["proves"]), plan, rows)
    rec.require("REQ-TWN-008", "+5 % mutants that survive over the whole pin registry", value=len(surviving), unit="count",
                note=f"not judged: REQ-TWN-008 is {table.get('REQ-TWN-008', {}).get('state', 'open')}; "
                     "the harness has power over the pins that exist")
    rec.require("REQ-TWN-008", "basis keys named by a requirement that a pin holds", value=len([k for k in pinned_keys if k in named_keys]),
                unit="count", note=f"not judged: of {len(named_keys)} such keys")
    rec.output("requirements", table)
    rec.note("Evidence class: test results of this repository. A pin compares a number the code or a committed study "
             "computes with the design basis; it says nothing about hardware. Nothing was built or measured.")
    rec.note("A requirement is judged only after its owner has declared it complete in requirements.yaml. "
             "Until then the row states how many pins name it and is not a verdict.")
    rec.note("The counts of the test run (outputs.tests) are those of the moment of the run; the test files of "
             f"{' and '.join(TEST_FOLDERS)} other than the pin modules are not inputs of this record.")
    rec.write()
    return 0


if __name__ == "__main__":
    sys.exit(main())
