"""Pins of this package: relations that the numbers of the design basis must satisfy.

The basis states some numbers twice, once as a constant and once as its
consequence. A pin ties the consequence to the constants, so that neither can
be corrected alone.
"""
from __future__ import annotations

import json
from pathlib import Path

from nv_maser import basis, constants

from .._pins import pin

REPO = Path(__file__).resolve().parents[2]
C1_RESULTS = "studies/design_basis/_chief/c1_baseline_head/results.json"
C1 = REPO / C1_RESULTS


@pin("basis.nv_crossing_field_T", requirement="REQ-TWN-003",
     basis_key="const_nv_ground_state_crossing_T", rel=1e-4)
def test_the_crossing_field_is_the_zero_field_splitting_over_gamma():
    """Ground-state level crossing: gamma B = D."""
    return constants.NV_ZERO_FIELD_SPLITTING_HZ / constants.NV_GAMMA_HZ_PER_T


@pin("basis.maser_field_for_its_frequency_T", requirement=("REQ-TWN-003", "REQ-GMD-002"),
     basis_key="maser_b0_T", rel=1e-4)
def test_the_maser_field_is_the_one_its_frequency_needs():
    """Above the crossing the maser line is f = gamma B - D."""
    frequency = basis.value("maser_frequency_Hz")
    return (frequency + constants.NV_ZERO_FIELD_SPLITTING_HZ) / constants.NV_GAMMA_HZ_PER_T


@pin("basis.plate_larmor_Hz", requirement="REQ-PLT-006", basis_key="plate_larmor_Hz", rel=1e-3)
def test_the_larmor_frequencies_follow_from_the_field_table():
    return [constants.PROTON_GAMMA_HZ_PER_T * b0 for b0 in basis.value("plate_b0_on_axis_T")]


def _first_cassette() -> dict:
    """The c1 results of the cassette the basis builds first."""
    cubes = [basis.value(f"plate_cubes_{axis}_count") for axis in ("along_b0", "across", "deep")]
    results = json.loads(C1.read_text(encoding="utf-8"))
    return results["cassettes"]["x".join(str(n) for n in cubes)]


@pin("c1.plate_b0_on_axis_T", requirement="REQ-PLT-005", basis_key="plate_b0_on_axis_T", rel=2e-3,
     reads=[C1_RESULTS])
def test_the_field_table_of_the_basis_is_the_one_c1_computed():
    return [b0 * 1e-3 for b0 in _first_cassette()["A_axis"]["b0_mT"]]


@pin("c1.plate_gradient_T_per_m", requirement="REQ-PLT-007", basis_key="plate_gradient_T_per_m", rel=2e-3,
     reads=[C1_RESULTS])
def test_the_gradient_table_of_the_basis_is_the_one_c1_computed():
    return _first_cassette()["A_axis"]["grad_T_per_m"]


# REQ-TWN-005 asks for 1 %. The basis rounds the table to three digits (at most 0.18 % for the
# smallest entry), and c1 lies within 0.14 % of it; 0.5 % covers the rounding and no more.
@pin("c1.snr_per_root_second_model", requirement=("REQ-SEQ-004", "REQ-TWN-005"),
     basis_key="perf_snr_per_root_second_model", rel=0.005, reads=[C1_RESULTS])
def test_the_snr_table_of_the_basis_is_the_one_c1_computed():
    return [point["snr_rt_s"] for point in _first_cassette()["B_one_frequency_passive"]]


@pin("c1.plate_mass_kg", requirement="REQ-PLT-001", basis_key="plate_mass_kg", rel=1e-3, reads=[C1_RESULTS])
def test_the_magnet_mass_of_the_basis_is_the_one_c1_computed():
    return _first_cassette()["magnet_mass_kg"]
