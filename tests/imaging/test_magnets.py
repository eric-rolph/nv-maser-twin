"""The plate of the design basis, its cassettes, and the magnet families kept beside it."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from nv_maser import basis
from nv_maser.imaging import magnets
from nv_maser.imaging._const import GAMMA_BAR
from nv_maser.imaging._inputs import NDFEB_DENSITY_KG_PER_M3
from nv_maser.imaging.plate import Plate, plate_from_cubes

from .._pins import pin
from . import _reference as ref

MM = 1e-3
STATIONS = np.array([5, 10, 15, 20]) * MM
VERIFIED = "docs/design-basis/research/_verify_imaging.md"
V01 = "studies/design_basis/_verify_imaging/v01_fields/results.json"


# ── the plate ─────────────────────────────────────────────────────────────────


def test_the_plate_is_built_from_the_keys_of_the_basis() -> None:
    plate = Plate.from_basis()

    assert (plate.cubes_along_b0, plate.cubes_across, plate.cubes_deep) == (
        basis.value("plate_cubes_along_b0_count"),
        basis.value("plate_cubes_across_count"),
        basis.value("plate_cubes_deep_count"),
    )
    assert plate.cube_count == basis.value("plate_cube_count")
    assert plate.cube_edge_m == basis.value("plate_cube_edge_m")
    assert plate.joint_m == basis.value("plate_joint_nominal_m")
    assert plate.remanence_T == basis.value("plate_remanence_T")
    assert plate.face_to_skin_m == basis.value("plate_face_to_skin_m")
    assert plate.pitch_m == pytest.approx(basis.value("plate_pitch_m"), rel=1e-12, abs=0)
    assert plate.outline_m == pytest.approx(basis.value("plate_outline_m"), rel=1e-9)
    assert plate.mass_kg == pytest.approx(basis.value("plate_mass_kg"), rel=1e-12, abs=0)
    assert plate.mass_kg <= basis.requirement("REQ-PLT-001").limit("plate_mass_max_kg")


def test_the_cubes_sit_on_the_pitch_behind_the_face_and_point_along_b0() -> None:
    plate = Plate.from_basis()
    blocks = plate.blocks()
    centres = np.array([b.position_m for b in blocks])

    assert len(blocks) == plate.cube_count
    assert np.allclose(centres.mean(axis=0)[:2], 0.0, atol=1e-15), "the plate is centred on the axis"
    assert np.allclose(centres[:, 2], -plate.face_to_skin_m - plate.cube_edge_m / 2)
    assert np.unique(np.round(centres[:, 0] / plate.pitch_m * 2)).size == plate.cubes_along_b0
    assert np.diff(np.unique(np.round(centres[:, 0], 9))) == pytest.approx(plate.pitch_m)
    assert {b.polarisation_T for b in blocks} == {(plate.remanence_T, 0.0, 0.0)}
    assert {b.dimension_m for b in blocks} == {(plate.cube_edge_m,) * 3}
    # the top face of every cube is the magnet face
    assert centres[:, 2].max() + plate.cube_edge_m / 2 == pytest.approx(-plate.face_to_skin_m)


def test_a_second_layer_of_cubes_lies_behind_the_first() -> None:
    deep = Plate.from_basis(cubes_deep=2)
    z = sorted({round(b.position_m[2], 9) for b in deep.blocks()})

    assert len(deep.blocks()) == 2 * Plate.from_basis().cube_count
    assert z[1] - z[0] == pytest.approx(deep.pitch_m)
    assert deep.axis_field([0.01])[0][0] > Plate.from_basis().axis_field([0.01])[0][0]


def test_b0_is_parallel_to_the_skin_on_the_axis_and_even_across() -> None:
    plate = Plate.from_basis()
    on_axis = plate.b0(np.stack([0 * STATIONS, 0 * STATIONS, STATIONS], 1))

    # above the middle of a plate magnetised along +x the field returns along -x
    assert np.all(on_axis[:, 0] < 0)
    assert np.abs(on_axis[:, 1:]).max() < 1e-12 * np.abs(on_axis[:, 0]).min()
    left, right = plate.b0([[0.004, 0.007, 0.01]]), plate.b0([[0.004, -0.007, 0.01]])
    assert np.linalg.norm(left) == pytest.approx(np.linalg.norm(right), rel=1e-12, abs=0)


@pytest.mark.parametrize("cubes_along_b0", [6, 8])
def test_the_plate_of_touching_cubes_is_the_verified_field_table(cubes_along_b0: int) -> None:
    """Touching cubes with the face 6.0 mm behind the skin: the first verifier's independent closed form.

    References: row 2 of the verification report (6 along) and the validation
    block of c1 (8 along). Found: 6e-5 on the field, 4e-4 on the gradient.
    """
    table_b0 = {6: (98.08, 86.43, 74.84, 64.06), 8: (70.796, 65.165, 59.109, 52.997)}
    table_g = {6: (2.268, 2.355, 2.254, 2.046), 8: (1.056, 1.182, 1.228, 1.208)}
    plate = Plate.from_basis(cubes_along_b0, joint_m=0.0, face_to_skin_m=6.0 * MM)
    b, g = plate.axis_field(STATIONS)

    assert b * 1e3 == pytest.approx(table_b0[cubes_along_b0], rel=1e-4)
    assert np.abs(g) == pytest.approx(table_g[cubes_along_b0], rel=1e-3)
    assert np.all(g < 0), "the field falls with depth: frequency selects depth"
    in_c1 = {v["check"]: v for v in ref.c1()["V_validation"]}
    for check, entry in in_c1.items():
        if check.startswith(f"{cubes_along_b0}x8x1 touching cubes") and "on-axis B0" in check:
            assert list(entry["reference"]) == list(table_b0[cubes_along_b0]), "the table is the one c1 used"


def test_the_dipole_moment_of_the_six_along_plate_is_the_verified_one() -> None:
    plate = Plate.from_basis(6, joint_m=0.0, face_to_skin_m=6.0 * MM)
    moment = magnets.dipole_moment(plate.collection())

    assert np.linalg.norm(moment) == pytest.approx(113.45, rel=1e-4)
    assert moment[0] > 0 and abs(moment[1]) + abs(moment[2]) < 1e-9
    # closed form: remanence x volume / mu0
    assert moment[0] == pytest.approx(1.45 * 48 * 0.0127**3 / (4e-7 * math.pi), rel=1e-12)


def test_the_axis_field_of_a_cassette_is_the_one_c1_computed() -> None:
    """Field, gradient and Larmor frequency without the coil: section A of c1, three cassettes."""
    for n, built in ref.cassettes().items():
        b, g = built.plate.axis_field(built.depths_m)
        stored = ref.c1_cassette(n)["A_axis"]
        assert b * 1e3 == pytest.approx(stored["b0_mT"], rel=1e-9)
        assert np.abs(g) == pytest.approx(stored["grad_T_per_m"], rel=1e-9)
        assert GAMMA_BAR * b / 1e6 == pytest.approx(stored["f0_MHz"], rel=1e-7)


def test_joints_and_remanence_move_the_field_as_c1_found() -> None:
    """Sensitivities of section A of c1: a wider joint and a weaker cube lower the field."""
    stored = ref.c1_cassette(ref.first_build())["A_sensitivity"]
    nominal = Plate.from_basis().axis_field(STATIONS)[0]
    wide = Plate.from_basis(joint_m=0.10 * MM).axis_field(STATIONS)[0]
    weak = Plate.from_basis(remanence_T=1.42).axis_field(STATIONS)[0]

    assert wide[1] / nominal[1] - 1 == pytest.approx(stored["joint_0p10_mm"]["b0_rel_change_at_10mm"], rel=1e-6)
    assert weak * 1e3 == pytest.approx(stored["br_1p42_T"]["b0_mT"], rel=1e-9)
    assert weak / nominal == pytest.approx(1.42 / 1.45, rel=1e-12, abs=0), "the field is linear in the remanence"


def test_a_plate_from_a_list_of_cubes_is_the_same_magnet() -> None:
    plate = Plate.from_basis()
    cubes = [
        dict(pos_mm=[1e3 * v for v in block.position_m], pol=[1.0, 0.0, 0.0]) for block in plate.blocks()
    ]
    listed = plate_from_cubes(cubes, plate.cube_edge_m, plate.remanence_T)
    point = [[0.003, -0.002, 0.012]]

    # every component within 1e-12 of the magnitude of the field (the small ones are sums that cancel)
    field = plate.b0(point)
    assert np.atleast_2d(listed.getB(point)) == pytest.approx(field, rel=1e-12, abs=1e-12 * np.linalg.norm(field))


def test_the_joint_between_chains_can_differ_from_the_joint_inside_a_chain() -> None:
    wide = Plate.from_basis(joint_across_m=0.2 * MM)
    ys = np.unique(np.round([b.position_m[1] for b in wide.blocks()], 9))

    assert np.diff(ys) == pytest.approx(wide.cube_edge_m + 0.2 * MM)
    assert wide.outline_m[1] > Plate.from_basis().outline_m[1]
    assert wide.outline_m[0] == Plate.from_basis().outline_m[0]


# ── the three-block magnet: an optional second head with a saddle ─────────────


def second_head():
    return magnets.three_block_second_head(standoff=6.0 * MM)


def verified_three_block() -> dict:
    """The first verifier's record of this magnet (independent closed form of the cuboid field)."""
    return json.loads((ref.REPO / V01).read_text(encoding="utf-8"))["E_hardware_marble"]


@pin("imaging.three_block.b0_on_axis_T", requirement="REQ-TWN-005", rel=1e-4, reads=[V01],
     expected=[verified_three_block()["on_axis"][d]["b0_mT"] * 1e-3 for d in ("5", "10", "15", "20")],
     source=f"{V01} (E_hardware_marble; row 13 of {VERIFIED}: 45.5 / 45.1 / 44.5 / 42.2 mT)")
def test_the_three_block_magnet_has_a_flat_field_near_45_mT():
    collection, _, _ = second_head()
    return np.linalg.norm(collection.getB(np.stack([0 * STATIONS, 0 * STATIONS, STATIONS], 1)), axis=1)


# The verifier found the sign changes on a grid of 0.1 mm (8.15 and 9.65 mm, printed as 8.2 and
# 9.7); a root finder gives 8.196 and 9.635 mm here. The tolerance is that grid step.
@pin("imaging.three_block.saddle_depths_m", requirement="REQ-TWN-005", abs=0.1e-3, reads=[V01],
     expected=[d * 1e-3 for d in verified_three_block()["gradient_zero_crossings_depth_mm"]],
     source=f"{V01} (E_hardware_marble): the gradient on the axis changes sign twice near 10 mm")
def test_the_three_block_magnet_has_its_saddle_near_10_mm():
    """Between the two sign changes of the gradient the field is flat to second order."""
    collection, _, _ = second_head()
    return magnets.axis_gradient_zeros(collection, 3 * MM, 20 * MM)


def test_the_three_block_magnet_cannot_resolve_depth_and_the_plate_can() -> None:
    """Why the plate is the magnet of the head: its gradient never changes sign between the stations."""
    collection, mass, info = second_head()
    plate = Plate.from_basis()

    assert info["family"] == "three_block"
    assert mass == pytest.approx(0.947, abs=0.001)
    assert len(magnets.axis_gradient_zeros(collection, 3 * MM, 20 * MM)) == 2
    assert magnets.axis_gradient_zeros(plate.collection(), 3 * MM, 22 * MM, step=0.5 * MM) == []
    field = np.linalg.norm(collection.getB(np.stack([0 * STATIONS, 0 * STATIONS, STATIONS], 1)), axis=1)
    assert field.max() / field.min() < 1.08, "5 to 20 mm share one frequency band within 8 %"
    b_plate = plate.axis_field(STATIONS)[0]
    assert b_plate[0] / b_plate[-1] > 1.3


# ── the other families of the panel's comparison ──────────────────────────────


def test_every_family_decodes_to_a_magnet_of_the_asked_mass() -> None:
    vectors = {
        "bar_z": [50, 50],
        "block_x": [60, 50],
        "u_halbach": [10, 30, 60, 0.3, 0.5, 1.0, -1],
        "three_block": [29.49, 18.71, 23.72, 63.5, 0.3, 7.6],
        "barrel": [40, 0.5, 0.2, 0.8, 5.0, -1],
    }
    assert set(vectors) == set(magnets.FAMILIES)
    for family, x in vectors.items():
        assert len(x) == len(magnets.FAMILIES[family][0])
        decoded = magnets.decode(family, x, 1.0, 6.0 * MM)
        assert decoded is not None, family
        collection, mass, info = decoded
        assert mass == pytest.approx(1.0, rel=1e-9), family
        assert info["family"] == family
        volume = sum(_volume(source) for source in collection.sources_all)
        assert volume * NDFEB_DENSITY_KG_PER_M3 == pytest.approx(1.0, rel=1e-9), family
        top = max(source.position[2] + _half_height(source) for source in collection.sources_all)
        assert top == pytest.approx(-6.0 * MM), "the top face is the plane z = -standoff"
    with pytest.raises(ValueError):
        magnets.decode("sphere", [1.0], 1.0, 6.0 * MM)


def _volume(source) -> float:
    d = source.dimension
    if len(d) == 3:
        return float(np.prod(d))
    if len(d) == 2:
        return float(np.pi * d[0] ** 2 / 4 * d[1])
    return float(np.pi * (d[1] ** 2 - d[0] ** 2) * d[2])


def _half_height(source) -> float:
    d = source.dimension
    return 0.5 * float(d[2] if len(d) in (3, 5) else d[1])


@pytest.mark.parametrize(
    ("family", "x", "mass"),
    [
        ("bar_z", [90, 90], 0.2),                              # thinner than 4 mm
        ("block_x", [20, 20], 1.0),                            # deeper than the envelope
        ("u_halbach", [45, 45, 60, 0.3, 0.5, 0.5, 1], 1.0),    # wider than the envelope
        ("u_halbach", [3, 30, 60, 0.3, 0.5, 0.5, 1], 1.0),     # centre block does not fit the gap
        ("three_block", [10, 30, 30, 60, 0.3, 5], 1.0),        # blocks overlap
        ("barrel", [15, 0.15, 0.2, 0.8, 5.0, 1], 1.0),         # bore too small
        ("barrel", [40, 0.2, 0.3, 0.2, 5.0, 1], 1.0),          # plug thinner than 2 mm radius
    ],
)
def test_a_geometry_that_cannot_be_built_is_refused(family: str, x: list[float], mass: float) -> None:
    assert magnets.decode(family, x, mass, 6.0 * MM) is None


def test_the_field_directions_of_the_families_are_as_described() -> None:
    """B0 on the axis: along the skin for the in-plane families, towards the skin for bar and barrel."""
    point = np.array([[0.0, 0.0, 0.01]])
    along = {
        "block_x": magnets.block_x(0.06, 0.05, 0.03, 6 * MM)[0],
        "u_halbach": magnets.u_halbach(0.01, 0.03, 0.03, 0.06, 0.0, 0.0, 0.0, 6 * MM)[0],
        "three_block": second_head()[0],
    }
    towards = {
        "bar_z": magnets.bar_z(0.05, 0.05, 0.03, 6 * MM)[0],
        "barrel": magnets.barrel(0.04, 0.02, 0.03, 0.0, 0.0, 0.0, 1.0, 6 * MM)[0],
    }
    for name, collection in along.items():
        field = magnets.b0_of(collection)(point)[0]
        assert abs(field[2]) < 1e-9 * abs(field[0]) and abs(field[0]) > 1e-3, name
    for name, collection in towards.items():
        field = magnets.b0_of(collection)(point)[0]
        assert abs(field[0]) < 1e-9 * abs(field[2]) and abs(field[2]) > 1e-3, name
    assert magnets.remanence() == basis.value("plate_remanence_T")


def test_a_centre_block_strengthens_the_u_magnet_above_and_a_plug_shapes_the_barrel() -> None:
    point = np.array([[0.0, 0.0, 0.01]])
    plain = magnets.u_halbach(0.02, 0.03, 0.03, 0.06, 0.0, 0.0, 0.0, 6 * MM)
    aided = magnets.u_halbach(0.02, 0.03, 0.03, 0.06, 0.015, 0.01, 0.0, 6 * MM, sign_c=-1.0)
    opposed = magnets.u_halbach(0.02, 0.03, 0.03, 0.06, 0.015, 0.01, 0.0, 6 * MM, sign_c=+1.0)
    fields = [abs(magnets.b0_of(m[0])(point)[0, 0]) for m in (opposed, plain, aided)]

    assert fields[0] < fields[1] < fields[2]
    assert aided[1] > plain[1]
    ring = magnets.barrel(0.04, 0.02, 0.03, 0.0, 0.0, 0.0, 1.0, 6 * MM)
    plugged = magnets.barrel(0.04, 0.02, 0.03, 0.015, 0.01, 0.005, -1.0, 6 * MM)
    assert plugged[1] > ring[1]
    assert np.linalg.norm(magnets.dipole_moment(plugged[0])) < np.linalg.norm(magnets.dipole_moment(ring[0]))


def test_the_optional_parts_of_a_family_are_left_out_below_two_per_cent() -> None:
    """A centre block or plug of less than 2 % of the mass is not built."""
    plain_u = magnets.decode("u_halbach", [10, 30, 60, 0.01, 0.5, 0.5, -1], 1.0, 6.0 * MM)
    plate_under = magnets.decode("u_halbach", [10, 30, 60, 0.3, 0.5, 1.0, -1], 1.0, 6.0 * MM)
    block_in_gap = magnets.decode("u_halbach", [20, 30, 60, 0.2, 0.5, 0.3, 1], 1.0, 6.0 * MM)
    ring = magnets.decode("barrel", [40, 0.5, 0.01, 0.8, 5.0, -1], 1.0, 6.0 * MM)

    assert len(plain_u[0].sources_all) == 2 and len(ring[0].sources_all) == 1
    assert len(plate_under[0].sources_all) == 3 and plate_under[2]["dc"] == pytest.approx(plate_under[2]["h"])
    assert block_in_gap[2]["wc"] <= 0.02 - 0.5 * MM and block_in_gap[2]["sign_c"] == 1.0
    assert block_in_gap[2]["dc"] == pytest.approx(0.3 * block_in_gap[2]["h"])
