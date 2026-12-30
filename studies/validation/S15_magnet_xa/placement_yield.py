"""What a diamond off the mapped spot costs, applied to all 600 builds of tier specified.

The placement study (offset.py) takes 48 builds through the commissioning with the diamond displaced.
Those 48 are the first builds of the Monte Carlo and end better than the 600. This script takes the
cost of every displacement build by build and adds costs drawn at random to the 600 builds. It reads
only the committed chunk files, takes about a second and writes nothing:

    python studies/validation/S15_magnet_xa/placement_yield.py

Every number is from a model; nothing has been built or measured.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CHUNKS = Path(__file__).resolve().parent / "mc"
LIMIT_UT = 3.0  # REQ-SHM-005
DRAWS = 2000
SEED = 15


def final_spreads() -> np.ndarray:
    """rms spread after tray and coils of the 600 builds, in uT."""
    files = sorted(CHUNKS.glob("A_specified_[0-9]*.json"))
    return 1e6 * np.array([build["base"]["final"] for f in files for build in json.loads(f.read_text(encoding="utf-8"))["builds"]])


def main() -> None:
    all_builds = final_spreads()
    study = json.loads((CHUNKS / "A_specified_offset.json").read_text(encoding="utf-8"))["builds"]
    centred = 1e6 * np.array([build["none"]["final"] for build in study])
    for name, x in ((f"all {len(all_builds)} builds", all_builds), (f"the {len(centred)} builds of the placement study", centred)):
        print(f"{name}: median {np.median(x):.2f}, 90th percentile {np.percentile(x, 90):.2f} uT, {100 * np.mean(x <= LIMIT_UT):.1f} % at or below {LIMIT_UT:g} uT")
    rng = np.random.default_rng(SEED)
    for case in study[0]:
        if case == "none" or not isinstance(study[0][case], dict):
            continue
        cost = 1e6 * np.array([build[case]["final"] for build in study]) - centred
        shares = [100 * np.mean(all_builds + rng.choice(cost, len(all_builds)) <= LIMIT_UT) for _ in range(DRAWS)]
        low, high = np.percentile(shares, [2.5, 97.5])
        print(f"{case}: costs {cost.mean():.2f} uT in the mean (standard error {cost.std(ddof=1) / len(cost) ** 0.5:.2f}); "
              f"on the {len(all_builds)} builds {np.mean(shares):.1f} % at or below {LIMIT_UT:g} uT ({low:.1f} to {high:.1f})")


if __name__ == "__main__":
    main()
