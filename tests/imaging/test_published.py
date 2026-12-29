"""Published sensors against the calculator, with numbers (REQ-TWN-005).

Nothing of this design was built, so the only measurements the calculator can
be held against are those of instruments that others built. Agreement is
pinned where there is agreement; where there is none, the disagreement is
pinned as what it is, with its ratio, so that it cannot quietly turn into a
claim of validation.

The references typed here are the numbers the papers report (as the imaging
memo quotes them, section 6 and its reference list) and the model values the
imaging panel recorded in its study s01.
"""
from __future__ import annotations

import functools

import pytest

from nv_maser.imaging import published

from .._pins import pin
from . import _reference as ref

TWIN = "REQ-TWN-005"
S01 = f"{ref.PANEL}/s01_validate/results.json"
GREER = "Greer, Chen and Mandal 2019, J. Magn. Reson. 308, 106591"


@functools.cache
def greer() -> dict:
    return published.greer_2019()


@functools.cache
def sherman() -> dict:
    return published.sherman_2024()


def recorded(block: str) -> dict:
    return ref.panel("s01_validate")[block]


# ── Greer 2019 ────────────────────────────────────────────────────────────────


@pin("imaging.greer2019.b1_per_ampere", requirement=TWIN, expected=164.3e-6, rel=0.01,
     source=f"{GREER}: the reported 180 degree pulse of 18 us at 63.1 W into 2 ohm implies 164.3 uT/A")
def test_greer_b1_per_ampere_is_the_one_the_reported_pulse_implies():
    """Model with the copper shield: 163.8 uT/A (free space would give 210)."""
    return greer()["b1_per_ampere_model_T_per_A"]


def test_greer_reported_pulse_gives_the_printed_reference() -> None:
    values = greer()

    assert values["b1_per_ampere_from_reported_pulse_T_per_A"] == pytest.approx(164.3e-6, rel=5e-4)
    assert values["b1_per_ampere_model_free_space_T_per_A"] > 1.25 * values["b1_per_ampere_model_T_per_A"], (
        "premise: the shield matters; a model without it would be 28 % high"
    )


def test_greer_slice_thickness_is_near_the_reported_one() -> None:
    """Model 0.62 mm against a reported 'about 0.7 mm'; accepted between 0.55 and 0.75 mm."""
    values = greer()

    assert 0.55e-3 <= values["slice_thickness_model_m"] <= 0.75e-3
    assert values["slice_thickness_model_m"] == pytest.approx(
        recorded("V8_greer2019")["slice_thickness_model_mm"] * 1e-3, rel=1e-6
    )
    assert values["slice_thickness_reported_m"] == 0.7e-3


@pin("imaging.greer2019.snr_per_scan_fov_25mm", requirement=TWIN, rel=0.03, reads=[S01],
     expected=ref.panel("s01_validate")["V8_greer2019"]["predicted_image_snr_per_scan"]["fov_25.0mm"],
     source=f"{S01} (V8), the model value the imaging panel recorded: 8.5 against a reported 'about 10'")
def test_greer_image_snr_per_scan_for_the_larger_field_of_view():
    return greer()["image_snr_per_scan_fov_25mm"]


@pin("imaging.greer2019.snr_per_scan_fov_13p5mm", requirement=TWIN, rel=0.03, reads=[S01],
     expected=ref.panel("s01_validate")["V8_greer2019"]["predicted_image_snr_per_scan"]["fov_13.5mm"],
     source=f"{S01} (V8), the model value for the other reading of the field of view: 2.5")
def test_greer_image_snr_per_scan_for_the_smaller_field_of_view():
    return greer()["image_snr_per_scan_fov_13p5mm"]


def test_greer_snr_is_stated_with_both_readings_and_claims_no_more() -> None:
    """8.5 and 2.5: the reported 10 lies within a factor 1.2 of the first reading and 4 of the second."""
    values = greer()
    large, small = values["image_snr_per_scan_fov_25mm"], values["image_snr_per_scan_fov_13p5mm"]

    assert large == pytest.approx(8.5, abs=0.05) and small == pytest.approx(2.5, abs=0.05)
    assert large / small == pytest.approx((25.0 / 13.5) ** 2)
    assert 0.8 < large / values["image_snr_per_scan_reported"] < 0.9
    assert values["echo_sum_gain"] == pytest.approx(recorded("V8_greer2019")["echo_sum_gain"], rel=1e-6)
    assert values["snr_single_echo_9mm_tube"] == pytest.approx(
        recorded("V8_greer2019")["snr_single_echo_9mm_tube"], rel=1e-6
    )


# ── McDaniel 2019 ─────────────────────────────────────────────────────────────


@pin("imaging.mcdaniel2019.inductance_H", requirement=TWIN, rel=0.01, reads=[S01],
     expected=ref.panel("s01_validate")["V4_litz_mrcap"]["model_L_uH"] * 1e-6,
     source=f"{S01} (V4), the model value the imaging panel recorded: 3.35 uH against a measured 3.5 uH")
def test_mcdaniel_inductance_model_value():
    return published.mcdaniel_2019()["inductance_model_H"]


def test_mcdaniel_inductance_is_within_five_per_cent_of_the_measured_one() -> None:
    values = published.mcdaniel_2019()

    assert values["inductance_measured_H"] == 3.5e-6
    assert values["inductance_model_H"] == pytest.approx(values["inductance_measured_H"], rel=0.05)


@pin("imaging.mcdaniel2019.resistance_model_over_measured", requirement=TWIN, expected=0.39, abs=0.02,
     source="McDaniel et al. 2019 measured 0.85 ohm at 2.67 MHz; the model gives 0.33 ohm: a recorded "
            "disagreement (docs/design-basis/research/imaging.md, section 4.2)")
def test_mcdaniel_winding_resistance_is_a_recorded_disagreement():
    return published.mcdaniel_2019()["resistance_model_over_measured"]


def test_mcdaniel_resistance_is_not_presented_as_agreement() -> None:
    values = published.mcdaniel_2019()

    assert values["resistance_verdict"] == "disagreement"
    assert values["resistance_measured_ohm"] == 0.85
    assert values["resistance_model_ohm"] == pytest.approx(0.33, abs=0.01)
    assert values["resistance_model_ohm"] < 0.5 * values["resistance_measured_ohm"], (
        "the model is low by more than a factor of two: no tolerance turns this into agreement"
    )
    assert values["resistance_model_ohm"] == pytest.approx(
        values["resistance_strand_part_ohm"] + values["resistance_proximity_part_ohm"]
    )
    assert values["resistance_same_coil_solid_wire_ohm"] < values["resistance_model_ohm"], (
        "at 2.67 MHz this Litz bundle is worse than a solid wire in the model, as the memo found"
    )


# ── Sherman 2024 ──────────────────────────────────────────────────────────────


@pin("imaging.sherman2024.predicted_over_reported_bound", requirement=TWIN, expected=0.73, abs=0.03,
     source="Sherman et al. 2024, Nat. Commun. 15, 440 report an SNR above 150 in 10 minutes; the model "
            "gives 109 with an assumed repetition time: a plausibility bound "
            "(docs/design-basis/research/imaging.md, section 4.2)")
def test_sherman_prediction_against_the_reported_lower_bound():
    return sherman()["predicted_over_reported_lower_bound"]


def test_sherman_is_a_plausibility_bound_and_not_a_validation() -> None:
    values = sherman()

    assert values["verdict"] == "bound"
    assert values["snr_10min_reported_lower_bound"] == 150.0
    assert values["snr_10min_predicted"] == pytest.approx(109.0, abs=1.0)
    assert values["snr_10min_predicted"] < values["snr_10min_reported_lower_bound"], (
        "the prediction lies below what was reported: the model does not overstate this instrument"
    )
    stored = recorded("V9_sherman2024")
    assert values["coil_q"] == pytest.approx(stored["coil_model"]["Q"], rel=1e-6)
    assert values["b1_per_ampere_T_per_A"] == pytest.approx(stored["coil_model"]["b1_uT_per_A"] * 1e-6, rel=1e-6)
    assert values["slice_fwhm_m"] == pytest.approx(stored["slice_fwhm_mm"] * 1e-3, rel=1e-6)


# ── corrections of the old architecture draft ─────────────────────────────────


@pin("imaging.draft.m0_at_50mT_A_per_m", requirement=TWIN, expected=1.543e-4, rel=1e-3,
     source="docs/design-basis/research/_verify_imaging.md, row 1 (independent closed form): 1.543e-4 A/m")
def test_the_equilibrium_magnetisation_at_50_mT():
    return published.draft_corrections()["m0_A_per_m"]


@pin("imaging.draft.b1_per_ampere_T_per_A", requirement=TWIN, expected=45.24e-6, rel=1e-3,
     source="docs/design-basis/research/_verify_imaging.md, row 1: 45.24 uT/A")
def test_b1_per_ampere_of_the_draft_coil():
    return published.draft_corrections()["b1_T_per_A"]


@pin("imaging.draft.emf_of_a_2mm_voxel_V", requirement=TWIN, expected=0.747e-9, rel=2e-3,
     source="docs/design-basis/research/_verify_imaging.md, row 1: 0.747 nV")
def test_the_signal_voltage_of_a_2_mm_voxel():
    return published.draft_corrections()["emf_V"]


def test_the_draft_was_wrong_by_the_factors_the_memo_states() -> None:
    values = published.draft_corrections()

    assert values["factor"]["m0"] == pytest.approx(9130, rel=1e-3)
    assert values["factor"]["b1"] == pytest.approx(10.0, rel=2e-3)
    assert values["factor"]["emf"] == pytest.approx(1.149e5, rel=2e-3)
    assert values["bandwidth_of_2mm_slab_at_3T_per_m_Hz"] == pytest.approx(255.5e3, rel=1e-3)
    assert values["draft"] == dict(m0_A_per_m=1.69e-8, b1_T_per_A=4.52e-6, emf_V=6.5e-15)
