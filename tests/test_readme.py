"""The front page says what the repository is, and its numbers are those of the design basis."""
from __future__ import annotations

from pathlib import Path

import pytest

from nv_maser import basis

REPO = Path(__file__).resolve().parent.parent

# What a visitor must learn from the front page before anything else.
STATEMENTS = (
    "Nothing has been built or measured",
    "not a medical device",
    "does not help the images",
    "## Known problems",
)


@pytest.fixture(scope="module")
def page() -> str:
    return (REPO / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("statement", STATEMENTS)
def test_the_front_page_says_what_the_repository_is_not(page: str, statement: str) -> None:
    assert statement in page


def test_the_front_page_claims_nothing_built(page: str) -> None:
    text = page.replace("Nothing has been built or measured", "").lower()
    for claim in ("has been built", "was built", "has been measured", "was measured", "we built"):
        assert claim not in text, claim


def test_the_numbers_of_the_front_page_are_those_of_the_design_basis(page: str) -> None:
    b = basis.load()
    at_5, at_10, at_15, at_20 = b["perf_time_to_snr20_s"]
    low, high = (x * 1e3 for x in b["grad_lateral_field_of_view_m"])
    station = b["plate_larmor_Hz"][-1] / 1e6
    for words in (
        f"{b['plate_cube_count']} stock magnet cubes",
        f"On a {b['sys_tether_length_m']:g} m cable",
        f"at {b['maser_frequency_Hz'] / 1e9:.3f} GHz in a field of {b['maser_b0_T'] * 1e3:.2f} mT",
        f"at least {b['sys_maser_module_distance_no_can_min_m']:g} m from the head",
        f"{at_5:.2f} s at 5 mm depth, {at_10:.1f} s at 10 mm, {at_15:.0f} s at 15 mm and {at_20:.0f} s at 20 mm",
        f"mixes tissue from about {b['perf_slice_depth_extent_at_10mm_model_m'] * 1e3:.1f} mm of depth",
        f"a patch {low:.0f} to {high:.0f} mm wide",
        f"{b['sys_head_mass_budget_kg']:.2f} kg by the parts list, against a limit of {b['sys_head_mass_max_kg']:.2f} kg",
        f"must stay at or below {b['safe_face_temperature_max_K'] - 273.15:.0f} °C",
        f"transmits at {station:.3f} MHz",
        f"the field over the diamond is even to {b['shim_spread_after_shimming_max_T'] * 1e6:.0f} µT",
        f"The current issue, {b['basis_id']},",
    ):
        assert words in page, words
    # the band of 47 CFR 18.303 that the page names
    assert 2.170 <= station <= 2.194, "the 20 mm station has moved: rewrite the known problem"
