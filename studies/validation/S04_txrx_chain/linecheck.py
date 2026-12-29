"""Guard for the requirement lines of a study that are expected not to be met (used by S04 and S11).

The gate (studies/validation/collect.py) waives a requirement by its id.  A requirement with several
result lines, some met and some not, would let a met line turn to not met without the gate noticing.
Each study therefore keeps a file ``expected_not_met.json`` next to its ``waivers.json``:

    {"lines": [{"id": "REQ-RCV-003", "quantity": "<the quantity text of the line>", "reason": "..."}]}

and records as a failed check every line that fails without being listed, every listed line that is
met, and (in a full run) every listed line that the run did not produce.
"""
from __future__ import annotations

import json
from pathlib import Path


def check_expected(rec, folder: Path, quick: bool) -> dict:
    """Compare the failing lines of the Record with expected_not_met.json; adds one validation check and returns the detail."""
    listed = {(e["id"], e["quantity"]) for e in json.loads((folder / "expected_not_met.json").read_text(encoding="utf-8"))["lines"]}
    produced = {(r["id"], r["quantity"]): r["passed"] for r in rec.data["requirements"]}
    unexpected = sorted(key for key, ok in produced.items() if ok is False and key not in listed)
    met_although_listed = sorted(key for key in listed if produced.get(key) is True)
    not_produced = [] if quick else sorted(key for key in listed if key not in produced)
    rec.validate("requirement lines that are not met against the list expected_not_met.json: lines that differ",
                 float(len(unexpected) + len(met_although_listed) + len(not_produced)), 0.0, 0.5,
                 "every line that may fail is named there with its reason; a quick run checks the lines it produces", relative=False)
    return dict(listed=len(listed), not_met=sum(ok is False for ok in produced.values()), not_met_but_not_listed=unexpected,
                listed_but_met=met_although_listed, listed_but_not_produced=not_produced)
