"""Collect the results of all validation studies into one manifest.

    python studies/validation/collect.py                    print the table and the open problems
    python studies/validation/collect.py --check            exit with code 1 if there is an open problem
    python studies/validation/collect.py --check --only S04,S11   look at these studies only
    python studies/validation/collect.py --write            also write MANIFEST.json and RESULTS.md

An open problem is: a results.json that is malformed or stale (computed for another version of the
design basis or of its input files), a study with only a --quick run, a failed solver check, a
verdict that does not follow from its numbers, or a requirement that is not met.  A requirement that
a study does not meet stays visible until the design or the requirement changes; a file
``waivers.json`` in the study folder, ``{"REQ-RFC-012": "reason and where it is tracked"}``, records
why the gate may pass meanwhile.

MANIFEST.json and RESULTS.md are written on the integration branch only (--write), never on the
branch of a single study, so that branches do not collide in them.

This file is a thin shim over ``nv_maser.results`` (``python -m nv_maser.results check | build |
verify`` are the same checks with more detail).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vp import ROOT  # noqa: E402  (puts the package of this tree on the path)

from nv_maser.results import checker, cli, manifest  # noqa: E402

KEYS = ("id", "title", "status", "quick", "validation", "requirements", "outputs", "basis_sha256", "versions", "runtime_s", "command")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cli.tolerant_output()
    do_check, write = "--check" in argv, "--write" in argv
    only = set(argv[argv.index("--only") + 1].split(",")) if "--only" in argv else None
    studies, problems = checker.check(ROOT, only)
    missing = None
    if only is None:
        simulations = {i for i, item in checker.load_basis(ROOT).validation.items() if item.kind == "simulation"}
        missing = len(simulations - {study.item for study in studies})
    if write:
        manifest.write(ROOT, manifest.build(ROOT, only))
    print("\n".join(cli.report(studies, problems, missing)))
    return 1 if (do_check and problems) else 0


if __name__ == "__main__":
    sys.exit(main())
