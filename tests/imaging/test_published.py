"""Published sensors against the calculator, with numbers (REQ-TWN-005).

Nothing of this design was built, so the only measurements the calculator can
be held against are those of instruments that others built. Agreement is
pinned where there is agreement; where there is none, or where it depends on
how a paper is read, that is pinned as what it is, with its ratio, so that it
cannot quietly turn into a claim of validation.

The references typed here are the numbers the papers report (as the imaging
memo quotes them, section 6 and its reference list) and the model values the
imaging panel recorded in its study s01.
"""
from __future__ import annotations

import functools
import math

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


HALF, LISTED, NINETY = published.GREER_READINGS
MEMO = ref.panel("s01_validate")["V8_greer2019"]


@pin("imaging.greer2019.b1_per_ampere", requirement=TWIN, expected=164.3e-6, rel=0.01,
     source=f"{GREER}: 18 us at 63.1 W into 2 ohm implies 164.3 uT/A if it is a true 180 degree pulse")
def test_greer_b1_per_ampere_if_the_refocusing_pulse_turns_180_degrees():
    """Model with the copper shield: 163.8 uT/A (free space would give 210)."""
    return greer()["b1_per_ampere_model_T_per_A"]


@pin("imaging.greer2019.b1_model_over_implied_if_13us_is_90_degrees", requirement=TWIN,
     expected=1.44, rel=0.01,
     source=f"{GREER}: 13 us at 63.1 W into 2 ohm implies 113.7 uT/A if it is a true 90 degree pulse; "
            "the model gives 163.8: a recorded disagreement under this reading")
def test_greer_b1_per_ampere_if_the_excitation_pulse_turns_90_degrees():
    return greer()["readings"][NINETY]["b1_model_over_implied"]


def test_greer_every_reading_of_the_pulses_is_returned() -> None:
    values = greer()
    readings = values["readings"]
    current = math.sqrt(2 * 63.1 / 2.0)

    assert (values["excitation_reported_s"], values["refocusing_reported_s"]) == (13e-6, 18e-6)
    assert [row["excitation_s"] for row in readings.values()] == pytest.approx([9e-6, 13e-6, 13e-6], rel=1e-9, abs=0)
    assert [row["refocusing_angle_deg"] for row in readings.values()] == pytest.approx([180, 180, 124.6], abs=0.05)
    # by hand: a pulse of angle a and length t needs B1 = 2 a / (gamma t) per ampere of peak current
    for name, angle, length in ((HALF, math.pi, 18e-6), (LISTED, math.pi, 18e-6), (NINETY, math.pi / 2, 13e-6)):
        by_hand = 2 * angle / (2.6752218708e8 * length * current)
        assert readings[name]["b1_per_ampere_implied_T_per_A"] == pytest.approx(by_hand, rel=1e-6, abs=0)
    assert values["b1_per_ampere_model_free_space_T_per_A"] > 1.25 * values["b1_per_ampere_model_T_per_A"], (
        "premise: the shield matters; a model without it would be 28 % high"
    )
    assert values["b1_per_ampere_simulated_by_the_paper_T_per_A"] == 45e-6, "fits none of the readings"
    assert min(r["b1_per_ampere_implied_T_per_A"] for r in readings.values()) > 2 * 45e-6
    assert values["verdict"].startswith("open"), "not an agreement: two of the readings contradict each other"


def test_a_sweep_for_the_best_signal_finds_the_reading_that_disagrees() -> None:
    """The paper swept its pulses for signal and found 13 and 18 us, a ratio of 1.4.

    In the model the best pair at a fixed B1 is 90 and 135 degrees, a ratio of
    1.5 (the paper quotes 1.4 to 1.6 from the literature). The reading "13 us
    is 90 degrees" lies within 1 % of that optimum; the reading of the memo is
    6 % below it and the listed pulses with a true 180 degrees 18 %.
    """
    best = published.best_pulse_angles()

    assert best["excitation_deg"] == pytest.approx(90.0, abs=9.0)
    assert best["refocusing_deg"] == pytest.approx(135.0, abs=9.0)
    assert 1.4 <= best["refocusing_over_excitation"] <= 1.6
    assert best[NINETY] > 0.985
    assert best[NINETY] > best[HALF] + 0.04 > best[LISTED] + 0.1


def test_greer_slice_thickness_is_near_the_reported_one() -> None:
    """0.62, 0.71 and 0.63 mm for the three readings against 'about 0.7 mm'; accepted between 0.55 and 0.75 mm."""
    values = greer()
    slices = [row["slice_thickness_model_m"] for row in values["readings"].values()]

    assert all(0.55e-3 <= thickness <= 0.75e-3 for thickness in slices), slices
    assert slices == pytest.approx([0.621e-3, 0.709e-3, 0.634e-3], rel=2e-3, abs=0)
    assert slices[0] == pytest.approx(MEMO["slice_thickness_model_mm"] * 1e-3, rel=1e-6)
    assert values["slice_thickness_reported_m"] == 0.7e-3


@pin("imaging.greer2019.snr_per_scan_fov_25mm", requirement=TWIN, rel=0.03, reads=[S01],
     expected=[MEMO["predicted_image_snr_per_scan"]["fov_25.0mm"], 7.113, 5.128],
     source=f"{S01} (V8) for the reading of the memo, 8.5; for the listed pulses and for 13 us as 90 degrees "
            "the values of this calculator when the readings were added, 7.1 and 5.1 (they hold the model "
            "still, they are not references); the paper reports 'about 10'")
def test_greer_image_snr_per_scan_for_the_larger_field_of_view():
    return [row["image_snr_per_scan_fov_25mm"] for row in greer()["readings"].values()]


@pin("imaging.greer2019.snr_per_scan_fov_13p5mm", requirement=TWIN, rel=0.03, reads=[S01],
     expected=[MEMO["predicted_image_snr_per_scan"]["fov_13.5mm"], 2.074, 1.495],
     source=f"{S01} (V8) for the reading of the memo, 2.5; the others as for the larger field of view")
def test_greer_image_snr_per_scan_for_the_smaller_field_of_view():
    return [row["image_snr_per_scan_fov_13p5mm"] for row in greer()["readings"].values()]


def test_greer_snr_is_low_under_every_reading_and_claims_no_more() -> None:
    """0.85, 0.71 and 0.51 of the reported 'about 10' with the larger field of view, 0.25 or less with the smaller."""
    values = greer()
    rows = values["readings"]
    large = [row["image_snr_per_scan_fov_25mm"] / values["image_snr_per_scan_reported"] for row in rows.values()]

    assert large == pytest.approx([0.85, 0.71, 0.51], abs=0.01)
    for row in rows.values():
        assert row["image_snr_per_scan_fov_25mm"] / row["image_snr_per_scan_fov_13p5mm"] == pytest.approx(
            (25.0 / 13.5) ** 2
        )
    assert values["echo_sum_gain"] == pytest.approx(MEMO["echo_sum_gain"], rel=1e-6)
    assert rows[HALF]["snr_single_echo_9mm_tube"] == pytest.approx(MEMO["snr_single_echo_9mm_tube"], rel=1e-6)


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


@pin("imaging.sherman2024.predicted_over_reported_bound", requirement=TWIN, expected=0.458, abs=0.015,
     source="Sherman et al. 2024, Nat. Commun. 15, 440 report an SNR above 150 in 10 minutes, ten scans of 16 "
            "averages; the model gives 69 for 160 averages: a plausibility bound. The imaging memo (section "
            "4.2) has 0.73 from 400 averages, an assumed repetition of 1.5 s that the paper contradicts")
def test_sherman_prediction_against_the_reported_lower_bound():
    return sherman()["predicted_over_reported_lower_bound"]


def test_sherman_is_a_plausibility_bound_and_not_a_validation() -> None:
    values = sherman()

    assert values["verdict"] == "bound"
    assert values["snr_10min_reported_lower_bound"] == 150.0
    assert values["averages_in_10min_reported"] == 160
    assert values["snr_10min_predicted"] == pytest.approx(values["snr_single_echo_muscle"] * math.sqrt(160))
    assert values["snr_10min_predicted"] == pytest.approx(68.7, abs=0.5)
    assert values["snr_10min_predicted"] < values["snr_10min_reported_lower_bound"], (
        "the prediction lies below what was reported, by a factor of 2.2 or more: it validates nothing"
    )
    stored = recorded("V9_sherman2024")
    # the memo's own figure follows from the same single echo and its 400 averages
    assert values["snr_single_echo_muscle"] * math.sqrt(400) == pytest.approx(108.6, abs=0.1)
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
