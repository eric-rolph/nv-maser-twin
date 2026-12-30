"""The head of the design basis, computed by the package, against the chief check c1 (REQ-TWN-005).

REQ-TWN-005 asks that one calculator reproduces the c1 table within 1 %. The
pins below hold every headline quantity of section 8.1 at the four depth
stations of the three cassettes against the committed results of c1, and the
quantities the basis carries as keys against those keys for the cassette of
the first build. Both references follow a re-issued basis: the results file
is read when the test module is imported, and a key is read when its pin is
judged.

The tolerance of every pin is the 1 % of REQ-TWN-005 (the key
``twn_benchmark_tolerance_fraction`` of a later issue is checked against it
below). The port itself agrees with c1 to about one part in 1e7; the
difference is the proton gyromagnetic ratio, which the basis rounds to eight
digits.
"""
from __future__ import annotations

import pytest

from nv_maser import basis
from nv_maser.imaging import _inputs, acceptance, head

from .._pins import pin
from . import _reference as ref

#: The first pin of a process computes four stations of three cassettes: about a minute and a
#: half. `-m "not slow"` leaves this module out; the cheap check of the same head is
#: test_magnets.py::test_the_axis_field_of_a_cassette_is_the_one_c1_computed.
pytestmark = pytest.mark.slow

C1 = [ref.C1_RESULTS]
SOURCE = f"{ref.C1_RESULTS}, rows B_one_frequency_passive of the three cassettes"
TOLERANCE = 0.01
TWIN = "REQ-TWN-005"
FIRST = ref.first_build()
CASSETTES = tuple(ref.cassettes())


def computed(quantity: str) -> list[float]:
    """One quantity at the four stations of every cassette, first build first."""
    return [value for n in CASSETTES for value in ref.stations(n, quantity)]


def from_c1(quantity: str) -> list[float]:
    return [value for n in CASSETTES for value in ref.c1_stations(n, quantity)]


def test_the_tolerance_of_the_pins_is_the_one_the_basis_states() -> None:
    assert "within 1 %" in basis.requirement(TWIN).value
    assert _inputs.number_or("twn_benchmark_tolerance_fraction", TOLERANCE) == TOLERANCE


def test_the_cassettes_are_the_three_of_the_basis_in_one_frame() -> None:
    """Same stack, coil and limits; only the cubes along B0 differ."""
    heads = ref.cassettes()
    first = heads[FIRST]

    assert list(heads) == [
        basis.value("plate_cubes_along_b0_count"),
        *basis.value("plate_alternative_cubes_along_b0_count"),
    ]
    assert len(heads) == 3
    for built in heads.values():
        assert built.plate.face_to_skin_m == first.plate.face_to_skin_m
        assert built.plate.cubes_across == first.plate.cubes_across
        assert built.coil.turns == first.coil.turns and built.coil.shield_z == first.coil.shield_z
        assert built.limits == first.limits and built.window == first.window
        assert built.depths_m == basis.value("plate_depth_m")
    assert [h.plate.name for h in heads.values()] == [f"{n}x8x1" for n in heads]
    with pytest.raises(ValueError, match="takes cassettes with"):
        head.Head.from_basis(5)


# ── acceptance 1: the c1 table at the four depths, three cassettes ────────────


@pin("imaging.c1.b0_T", requirement=("REQ-PLT-005", TWIN), expected=from_c1("b0_T"),
     source=SOURCE, rel=TOLERANCE, reads=C1)
def test_b0_on_the_axis_is_the_one_c1_computed():
    return computed("b0_T")


@pin("imaging.c1.larmor_Hz", requirement=("REQ-PLT-006", TWIN), expected=from_c1("larmor_Hz"),
     source=SOURCE, rel=TOLERANCE, reads=C1)
def test_the_larmor_frequency_is_the_one_c1_computed():
    return computed("larmor_Hz")


@pin("imaging.c1.gradient_T_per_m", requirement=("REQ-PLT-007", TWIN),
     expected=from_c1("gradient_T_per_m"), source=SOURCE, rel=TOLERANCE, reads=C1)
def test_the_static_gradient_is_the_one_c1_computed():
    return computed("gradient_T_per_m")


@pin("imaging.c1.b1_perp_T_per_A", requirement=("REQ-RFC-004", TWIN),
     expected=from_c1("b1_perp_T_per_A"), source=SOURCE, rel=TOLERANCE, reads=C1)
def test_b1_per_ampere_is_the_one_c1_computed():
    return computed("b1_perp_T_per_A")


@pin("imaging.c1.coil_q", requirement=TWIN, expected=from_c1("q"), source=SOURCE,
     rel=TOLERANCE, reads=C1)
def test_the_coil_q_is_the_one_c1_computed():
    return computed("q")


@pin("imaging.c1.snr_rectangular_pulses", requirement=("REQ-SEQ-004", TWIN),
     expected=from_c1("snr_per_root_second_rectangular_pulses"), source=SOURCE, rel=TOLERANCE,
     reads=C1)
def test_the_snr_with_rectangular_pulses_is_the_one_c1_computed():
    return computed("snr_per_root_second_rectangular_pulses")


@pin("imaging.c1.tank_shape_factor", requirement=("REQ-SEQ-004", TWIN),
     expected=from_c1("tank_shape_factor"), source=SOURCE, rel=TOLERANCE, reads=C1)
def test_the_tank_shape_factor_is_the_one_c1_computed():
    return computed("tank_shape_factor")


@pin("imaging.c1.snr_per_root_second", requirement=("REQ-SEQ-004", TWIN),
     expected=from_c1("snr_per_root_second"), source=SOURCE, rel=TOLERANCE, reads=C1)
def test_the_snr_per_root_second_is_the_one_c1_computed():
    return computed("snr_per_root_second")


# ── acceptance 2: the protocol ────────────────────────────────────────────────


@pin("imaging.c1.echo_spacing_s", requirement=("REQ-SEQ-001", TWIN),
     expected=from_c1("echo_spacing_s"), source=SOURCE, rel=TOLERANCE, reads=C1)
def test_the_echo_spacing_is_the_one_c1_computed():
    return computed("echo_spacing_s")


@pin("imaging.c1.echo_count", requirement=("REQ-SEQ-001", TWIN), expected=from_c1("echo_count"),
     source=SOURCE, rel=TOLERANCE, reads=C1)
def test_the_number_of_echoes_is_the_one_c1_computed():
    return computed("echo_count")


@pin("imaging.c1.repetition_time_s", requirement=("REQ-SEQ-001", TWIN),
     expected=from_c1("repetition_time_s"), source=SOURCE, rel=TOLERANCE, reads=C1)
def test_the_repetition_time_is_the_one_c1_computed():
    return computed("repetition_time_s")


@pin("imaging.c1.pulse_180_s", requirement=("REQ-SEQ-001", TWIN), expected=from_c1("pulse_180_s"),
     source=SOURCE, rel=TOLERANCE, reads=C1)
def test_the_pulse_length_is_the_one_c1_computed():
    return computed("pulse_180_s")


@pin("imaging.c1.gradient_times_echo_spacing", requirement=("REQ-SEQ-003", TWIN),
     expected=from_c1("gradient_times_echo_spacing_T_s_per_m"), source=SOURCE, rel=TOLERANCE,
     reads=C1)
def test_gradient_times_echo_spacing_is_the_one_c1_computed():
    return computed("gradient_times_echo_spacing_T_s_per_m")


# ── the same against the keys of the basis, cassette of the first build ───────


@pin("imaging.basis.b0_T", requirement=("REQ-PLT-005", TWIN), basis_key="plate_b0_on_axis_T",
     rel=TOLERANCE)
def test_b0_on_the_axis_is_the_table_of_the_basis():
    return ref.stations(FIRST, "b0_T")


@pin("imaging.basis.larmor_Hz", requirement=("REQ-PLT-006", TWIN), basis_key="plate_larmor_Hz",
     rel=TOLERANCE)
def test_the_larmor_frequency_is_the_table_of_the_basis():
    return ref.stations(FIRST, "larmor_Hz")


@pin("imaging.basis.gradient_T_per_m", requirement=("REQ-PLT-007", TWIN),
     basis_key="plate_gradient_T_per_m", rel=TOLERANCE)
def test_the_static_gradient_is_the_table_of_the_basis():
    return ref.stations(FIRST, "gradient_T_per_m")


@pin("imaging.basis.coil_q", requirement=TWIN, basis_key="coil_q_model", rel=TOLERANCE)
def test_the_coil_q_is_the_model_value_of_the_basis():
    return ref.stations(FIRST, "q")


@pin("imaging.basis.snr_rectangular_pulses", requirement=("REQ-SEQ-004", TWIN),
     basis_key="perf_snr_per_root_second_rectangular_pulses_model", rel=TOLERANCE)
def test_the_snr_with_rectangular_pulses_is_the_model_value_of_the_basis():
    return ref.stations(FIRST, "snr_per_root_second_rectangular_pulses")


@pin("imaging.basis.tank_shape_factor", requirement=("REQ-SEQ-004", TWIN),
     basis_key="perf_tank_shape_factor_model", rel=TOLERANCE)
def test_the_tank_shape_factor_is_the_model_value_of_the_basis():
    return ref.stations(FIRST, "tank_shape_factor")


@pin("imaging.basis.snr_per_root_second", requirement=("REQ-SEQ-004", TWIN),
     basis_key="perf_snr_per_root_second_model", rel=TOLERANCE)
def test_the_snr_per_root_second_is_the_model_value_of_the_basis():
    return ref.stations(FIRST, "snr_per_root_second")


@pin("imaging.basis.echo_spacing_s", requirement=("REQ-SEQ-001", TWIN),
     basis_key="seq_echo_spacing_s", rel=TOLERANCE)
def test_the_echo_spacing_is_the_one_of_the_basis():
    return ref.stations(FIRST, "echo_spacing_s")


@pin("imaging.basis.echo_count", requirement=("REQ-SEQ-001", TWIN), basis_key="seq_echo_count",
     rel=TOLERANCE)
def test_the_number_of_echoes_is_the_one_of_the_basis():
    return ref.stations(FIRST, "echo_count")


@pin("imaging.basis.repetition_time_s", requirement=("REQ-SEQ-001", TWIN),
     basis_key="seq_repetition_time_s", rel=TOLERANCE)
def test_the_repetition_time_is_the_one_of_the_basis():
    return ref.stations(FIRST, "repetition_time_s")


@pin("imaging.basis.gradient_times_echo_spacing", requirement=("REQ-SEQ-003", TWIN),
     basis_key="seq_gradient_times_echo_spacing_model_T_s_per_m", rel=TOLERANCE)
def test_gradient_times_echo_spacing_is_the_model_value_of_the_basis():
    return ref.stations(FIRST, "gradient_times_echo_spacing_T_s_per_m")


@pin("imaging.basis.snr_bring_up_amplifier", requirement=("REQ-SEQ-004", TWIN),
     basis_key="perf_snr_per_root_second_bring_up_amplifier_model", rel=TOLERANCE)
def test_the_snr_with_the_bring_up_amplifier_is_the_model_value_of_the_basis():
    return ref.stations(FIRST, "snr_per_root_second", "bring_up_amplifier")


if _inputs.has("coil_b1_perp_per_ampere_model_T_per_A"):
    # The first issue has B1 only as a minimum, rounded down by up to 1.4 %; a later issue
    # states the model value.

    @pin("imaging.basis.b1_perp_T_per_A", requirement=("REQ-RFC-004", TWIN),
         basis_key="coil_b1_perp_per_ampere_model_T_per_A", rel=TOLERANCE)
    def test_b1_per_ampere_is_the_model_value_of_the_basis():
        return ref.stations(FIRST, "b1_perp_T_per_A")


# ── the rest of the table ─────────────────────────────────────────────────────

PINNED = {
    "b0_T", "larmor_Hz", "gradient_T_per_m", "b1_perp_T_per_A", "q",
    "snr_per_root_second_rectangular_pulses", "tank_shape_factor", "snr_per_root_second",
    "echo_spacing_s", "echo_count", "repetition_time_s", "pulse_180_s",
    "gradient_times_echo_spacing_T_s_per_m",
}


@pytest.mark.parametrize("quantity", sorted(set(ref.C1_ROW) - PINNED))
def test_every_other_quantity_of_the_table_is_the_one_c1_computed(quantity: str) -> None:
    assert computed(quantity) == pytest.approx(from_c1(quantity), rel=TOLERANCE)


def test_the_table_of_the_head_is_its_operating_points() -> None:
    """One call returns the table of section 8.1: a row per station, every quantity in SI."""
    built = ref.cassettes()[FIRST]
    stored = ref.operating_points(FIRST)

    assert [p["depth_m"] for p in stored] == list(basis.value("plate_depth_m"))
    assert all(set(ref.C1_ROW) <= set(point) for point in stored)
    assert all(point["feasible"] and not point["zero_signal"] for point in stored)
    assert built.plate.mass_kg == pytest.approx(basis.value("plate_mass_kg"), rel=1e-9)
    assert built.plate.mass_kg == pytest.approx(ref.c1_cassette(FIRST)["magnet_mass_kg"], rel=1e-3)
    assert set(built.variants()) >= {"bring_up_amplifier", "damping_10us", "panel_method"}


def test_the_derated_snr_is_the_snr_times_the_derating_of_the_basis() -> None:
    derating = basis.value("perf_derating_fraction")
    for point in ref.operating_points(FIRST):
        assert point["snr_per_root_second_derated"] == pytest.approx(
            point["snr_per_root_second"] * derating, rel=1e-12, abs=0
        )
        assert point["snr_per_root_second"] == pytest.approx(
            point["snr_per_root_second_rectangular_pulses"] * point["tank_shape_factor"], rel=1e-12, abs=0
        )
        assert point["time_to_snr20_s"] == pytest.approx(
            (20.0 / point["snr_per_root_second_derated"]) ** 2, rel=1e-12, abs=0
        )


def test_the_head_of_the_basis_meets_its_own_acceptance() -> None:
    """The model values of the basis pass the limits of the basis: premise of every bench threshold."""
    verdicts = acceptance.judge(ref.operating_points(FIRST))

    assert [v.requirement for v in verdicts] == list(acceptance.REQUIREMENTS)
    assert all(v.passed for v in verdicts), [v for v in verdicts if not v.passed]


# ── the other rows of section 8.1 (cassette of the first build) ───────────────

#: variant of Head.variants -> key of c1, and whether c1 stores full rows or the SNR alone
VARIANT_ROWS = {
    "bring_up_amplifier": "B_one_frequency_passive_30W_amplifier",
}
VARIANT_SNR = {
    "receiver_22K": "B_one_frequency_passive_jfet_22K_snr_rt_s",
    "peak_power_60W": "B_one_frequency_passive_60W_snr_rt_s",
    "panel_method": "B_one_frequency_passive_panel_grid_snr_rt_s",
}
VARIANT_BRIEF = {
    "damping_10us": "B_one_frequency_Q_over_4_transient_10us",
    "damping_30us": "B_one_frequency_Q_over_4_transient_30us",
    "half_damping_10us": "B_one_frequency_Q_over_2_transient_10us",
    "rectangular_pulses": "B_one_frequency_passive_rectangular_pulses",
}


@pytest.mark.slow
@pytest.mark.parametrize("variant", sorted(VARIANT_SNR))
def test_the_snr_of_a_variant_is_the_one_c1_computed(variant: str) -> None:
    assert ref.stations(FIRST, "snr_per_root_second", variant) == pytest.approx(
        ref.c1_cassette(FIRST)[VARIANT_SNR[variant]], rel=TOLERANCE
    )


@pytest.mark.slow
@pytest.mark.parametrize("variant", sorted(VARIANT_BRIEF))
def test_the_rows_of_a_variant_are_the_ones_c1_computed(variant: str) -> None:
    rows = ref.c1_cassette(FIRST)[VARIANT_BRIEF[variant]]
    compared = 0
    for quantity, (key, factor) in ref.C1_ROW.items():
        if key not in rows[0] or rows[0][key] is None:
            continue
        mine = [value * factor for value in ref.stations(FIRST, quantity, variant)]
        assert mine == pytest.approx([row[key] for row in rows], rel=TOLERANCE), quantity
        compared += 1
    assert compared >= 3, "premise: c1 stores several quantities of this variant"


@pytest.mark.slow
def test_the_rows_with_the_bring_up_amplifier_are_the_ones_c1_computed() -> None:
    for quantity in ref.C1_ROW:
        assert ref.stations(FIRST, quantity, "bring_up_amplifier") == pytest.approx(
            ref.c1_stations(FIRST, quantity, VARIANT_ROWS["bring_up_amplifier"]), rel=TOLERANCE
        ), quantity


def test_the_rows_with_the_bring_up_amplifier_are_judged_against_their_own_limit() -> None:
    """REQ-SEQ-004 with the 30 W amplifier: the rows `Head.variants()` offers meet the limit for it."""
    points = ref.operating_points(FIRST, "bring_up_amplifier")
    verdict = acceptance.snr_per_root_second(points, amplifier="bring_up")

    assert verdict.limits == tuple(basis.value("perf_snr_per_root_second_acceptance_bring_up_amplifier_min"))
    assert verdict.passed, (verdict.values, verdict.limits)


@pytest.mark.slow
def test_damping_gains_what_the_basis_requires() -> None:
    """REQ-SEQ-010 of the basis: damping to Q/4 with a 10 us transient gains its minimum or more."""
    gain = [
        damped / passive
        for damped, passive in zip(
            ref.stations(FIRST, "snr_per_root_second", "damping_10us"),
            ref.stations(FIRST, "snr_per_root_second"),
        )
    ]
    assert min(gain) >= basis.value("perf_q_damping_snr_gain_min")
