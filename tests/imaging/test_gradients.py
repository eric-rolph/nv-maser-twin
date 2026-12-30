"""The gradient board: wire paths of its two layers and their efficiency (REQ-GRD-001, REQ-GRD-002)."""
from __future__ import annotations

import magpylib as magpy
import numpy as np
import pytest

from nv_maser import basis
from nv_maser.imaging import _inputs
from nv_maser.imaging._const import MU0
from nv_maser.imaging.gradients import LAYERS, GradientBoard, efficiency_key, segment_field

from .._pins import pin
from . import _reference as ref

MM = 1e-3
DEPTHS = basis.value("plate_depth_m")
#: The basis asks for the efficiency "within +-10 % of the twin"; the twin's own value is held
#: to the 1 % of REQ-TWN-005.
TOLERANCE = 0.01


def board() -> GradientBoard:
    return GradientBoard.from_basis()


@pin("imaging.gradient.gx_efficiency", requirement="REQ-GRD-001", basis_key=efficiency_key("gx"),
     rel=TOLERANCE)
def test_the_efficiency_of_the_gx_layer_is_the_one_of_the_basis():
    return board().efficiency("gx", DEPTHS)


@pin("imaging.gradient.gy_efficiency", requirement="REQ-GRD-002", basis_key=efficiency_key("gy"),
     rel=TOLERANCE)
def test_the_efficiency_of_the_gy_layer_is_the_one_of_the_basis():
    return board().efficiency("gy", DEPTHS)


def test_the_efficiency_against_the_minimum_the_basis_prints() -> None:
    """A basis with a model key of its own has a true minimum, and the model meets it without allowance.

    The first issue has no model key: it printed the model value, rounded to
    two digits, as the minimum. The model then lies below its own "minimum"
    wherever the rounding went up (Gx at 10 mm by 0.13 %, Gy at 15 mm by
    0.26 %): REQ-GRD-001 and REQ-GRD-002 are not met by that margin, and all
    that can be asked is that the model is the printed number within half a
    unit of its second digit (under 1 %).
    """
    built = board()
    for layer, requirement in (("gx", "REQ-GRD-001"), ("gy", "REQ-GRD-002")):
        minimum = basis.requirement(requirement).limit(f"grad_{layer[1]}_efficiency_min_T_per_m_per_A")
        model = built.efficiency(layer, DEPTHS)
        if _inputs.has(f"grad_{layer[1]}_efficiency_model_T_per_m_per_A"):
            assert all(m >= least for m, least in zip(model, minimum)), (layer, model, minimum)
        else:
            assert efficiency_key(layer).endswith("_min_T_per_m_per_A"), "the pin reads the same printed value"
            assert model == pytest.approx(minimum, rel=TOLERANCE, abs=0), (layer, model, minimum)
            short = [1 - m / least for m, least in zip(model, minimum) if m < least]
            assert short and max(short) < 0.005, "below the printed minimum at a station, by rounding only"


def test_the_planes_and_turns_of_the_board_come_from_the_basis() -> None:
    built = board()
    plane = basis.value("grad_board_behind_skin_m")
    face = basis.value("plate_face_to_skin_m")
    shield = basis.value("coil_wire_centre_to_skin_m") + basis.value("rf_shield_behind_coil_m")

    assert built.plane_m("gx") == -_inputs.number_or("grad_x_layer_behind_skin_m", plane)
    assert built.plane_m("gy") == -_inputs.number_or("grad_y_layer_behind_skin_m", plane)
    for layer in LAYERS:
        assert shield < -built.plane_m(layer) < face, "the board lies between the RF shield and the magnet"
    assert built.plane_m("gx") >= built.plane_m("gy"), "gx is the layer nearer the tissue, or both share a plane"
    assert built.turns_per_section == _inputs.number_or("grad_turns_per_section_count", 8)
    with pytest.raises(ValueError, match="the board has the layers"):
        built.turns("gz")


def test_the_geometry_without_a_key_is_the_one_the_panel_study_recorded() -> None:
    """Turns, pitch and plane of the memo's board, as its study s04 wrote them down."""
    stored = ref.panel("s04_gradients")["A_coils"]

    assert _inputs.GRAD_TURNS_PER_SECTION == stored["turns_per_section"]
    assert _inputs.GRAD_PITCH_M == pytest.approx(stored["pitch_mm"] * MM)
    assert _inputs.GRAD_GX_SECTION_M[0] == pytest.approx(10 * MM), "working legs at +-10 mm (REQ-GRD-001)"
    assert "legs at +-10 mm" in basis.requirement("REQ-GRD-001").parameter


def test_the_wire_paths_are_closed_turns_on_two_layers() -> None:
    built = board()
    gx, gy = built.turns("gx"), built.turns("gy")

    assert len(gx) == 2 * built.turns_per_section and len(gy) == 4 * built.turns_per_section
    for turn in gx + gy:
        vertices = np.array(turn.vertices_m)
        assert vertices.shape == (5, 3) and np.array_equal(vertices[0], vertices[-1])
        assert np.all(vertices[:, 2] == built.plane_m(turn.layer))
        steps = np.diff(vertices, axis=0)
        assert np.all((steps[:, 0] == 0) | (steps[:, 1] == 0)), "tracks run along x or along y"
    # gx: both sections wound the same way, mirror images in x
    assert {t.section for t in gx} == {0, 1} and {t.section for t in gy} == {0, 1, 2, 3}
    first, mirrored = np.array(gx[0].vertices_m), np.array(gx[built.turns_per_section].vertices_m)
    assert set(np.round(first[:, 0], 9)) == set(np.round(-mirrored[:, 0], 9))
    assert _signed_area(gx[0]) > 0 and _signed_area(gx[built.turns_per_section]) > 0
    # gy: the sense alternates from quadrant to quadrant
    senses = [np.sign(_signed_area(gy[q * built.turns_per_section])) for q in range(4)]
    assert senses == [1, -1, 1, -1]
    # turns of one section do not touch: each lies inside the one before
    outer, inner = np.array(gx[0].vertices_m), np.array(gx[1].vertices_m)
    assert inner[:, 0].min() == pytest.approx(outer[:, 0].min() + built.pitch_m)
    assert inner[:, 1].max() == pytest.approx(outer[:, 1].max() - built.pitch_m)


def _signed_area(turn) -> float:
    v = np.array(turn.vertices_m)
    return 0.5 * float(np.sum(v[:-1, 0] * v[1:, 1] - v[1:, 0] * v[:-1, 1]))


def test_the_track_length_is_that_of_the_panel_study() -> None:
    stored = ref.panel("s04_gradients")["A_coils"]
    built = board()

    assert built.track_length_m("gx") == pytest.approx(stored["Gx_two_wire_L10"]["wire_length_m"], rel=1e-9)
    assert built.track_length_m("gy") == pytest.approx(stored["Gy_quadrupole"]["wire_length_m"], rel=1e-9)


def test_in_one_plane_the_board_is_the_one_of_the_panel_study() -> None:
    """Both coils in the plane the panel computed them in: its efficiencies and linearity to 1e-9."""
    stored = ref.panel("s04_gradients")["A_coils"]
    flat = GradientBoard.from_basis(z_gx_m=stored["board_z_mm"] * MM, z_gy_m=stored["board_z_mm"] * MM)
    for layer, name in (("gx", "Gx_two_wire_L10"), ("gy", "Gy_quadrupole")):
        for depth in (5, 10, 15, 20):
            assert flat.gradient(layer, depth * MM) * 1e3 == pytest.approx(
                stored[name]["efficiency_mT_per_m_per_A"][str(depth)], rel=1e-9
            )
            assert flat.nonlinearity(layer, depth * MM) == pytest.approx(
                stored[name]["nonlinearity_over_pm10mm"][str(depth)], rel=1e-9
            )


def test_the_field_of_a_straight_segment_is_the_long_wire_formula() -> None:
    """Biot-Savart of one long segment against ``mu0 I / (2 pi r)``. Found: 2e-8 for 100 m at 10 mm."""
    field = segment_field([[0.0, 0.01, 0.0]], [[-50.0, 0.0, 0.0]], [[50.0, 0.0, 0.0]])

    assert field[0, 2] == pytest.approx(MU0 / (2 * np.pi * 0.01), rel=1e-6)
    assert abs(field[0, 0]) < 1e-20 and abs(field[0, 1]) < 1e-20
    assert segment_field([[0.0, 0.01, 0.0]], [[-50.0, 0.0, 0.0]], [[50.0, 0.0, 0.0]], current=3.0)[0, 2] == pytest.approx(3 * field[0, 2])


def test_the_gradient_of_two_long_wires_is_the_closed_form() -> None:
    """An anti-parallel pair of long wires: ``dBx/dx = 2 mu0 / pi * L h / (L^2 + h^2)^2`` on the axis.

    Found: 2.5e-5 for wires of 10 m (the finite length), as the panel's study.
    """
    half, height, dx = 10 * MM, 16.4 * MM, 0.1 * MM
    p0 = np.array([[half, -5.0, 0.0], [-half, 5.0, 0.0]])
    p1 = np.array([[half, 5.0, 0.0], [-half, -5.0, 0.0]])
    bx = segment_field([[dx, 0, height], [-dx, 0, height]], p0, p1)[:, 0]

    assert abs(bx[0] - bx[1]) / (2 * dx) == pytest.approx(
        2 * MU0 / np.pi * half * height / (half**2 + height**2) ** 2, rel=1e-4
    )


@pytest.mark.parametrize("layer", LAYERS)
def test_the_field_of_a_layer_agrees_with_an_independent_code(layer: str) -> None:
    """The segments of this module against magpylib polylines built from the same paths. Found: 1e-13."""
    built = board()
    other = magpy.Collection(
        *[magpy.current.Polyline(current=1.0, vertices=np.array(t.vertices_m)) for t in built.turns(layer)]
    )
    rng = np.random.default_rng(3)
    points = rng.uniform(-0.02, 0.02, (50, 3))
    points[:, 2] = rng.uniform(0.002, 0.025, 50)

    assert built.field(layer, points) == pytest.approx(other.getB(points), rel=1e-9, abs=1e-18)


def test_the_efficiency_falls_with_depth_and_the_centre_field_vanishes() -> None:
    built = board()
    for layer in LAYERS:
        efficiency = built.efficiency(layer, DEPTHS)
        assert all(a > b > 0 for a, b in zip(efficiency, efficiency[1:]))
        centre = built.field(layer, [[0.0, 0.0, 0.01]])[0]
        assert abs(centre[0]) < 1e-12 * efficiency[1], "an encoding coil adds no B0 offset on the axis"
        assert built.nonlinearity(layer, 0.01) < 0.5
