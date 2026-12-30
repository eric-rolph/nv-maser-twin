"""The exports of the imaging head for the hardware repository: generated, and current."""
from __future__ import annotations

import csv
import hashlib
import io

import pytest
import yaml

from nv_maser import basis
from nv_maser.imaging import export, head

from . import _reference as ref

FOLDER = ref.REPO / export.FOLDER


def stored(name: str) -> str:
    return (FOLDER / name).read_text(encoding="utf-8")


def rows(text: str) -> list[dict[str, str]]:
    """A table as the hardware repository reads it: `hwcheck.exports.read_csv` is this one line."""
    return list(csv.DictReader(io.StringIO(text, newline="")))


def record() -> dict:
    return yaml.safe_load(stored(export.GEOMETRY_RECORD))


def tables() -> dict:
    return yaml.safe_load(stored(export.TABLES_FILE))


def for_the_basis_in_force() -> bool:
    return tables()["basis_sha256"] == basis.sha256()


@pytest.mark.parametrize("name", [export.GEOMETRY_RECORD, export.TABLES_FILE])
def test_every_export_names_its_command_and_the_basis_it_was_computed_for(name: str) -> None:
    text = stored(name)
    content = yaml.safe_load(text)

    assert content["generated_by"] == export.COMMAND and export.COMMAND in text.splitlines()[1]
    assert "do not edit" in text
    assert content["basis_id"] and len(content["basis_sha256"]) == 64
    assert "othing was built or measured" in text
    assert "\r" not in text and text.endswith("\n")
    assert "measured value" not in text


@pytest.mark.parametrize("name", export.GEOMETRY_FILES)
def test_a_stored_table_is_read_by_the_reader_of_the_hardware_repository(name: str) -> None:
    """Column header on line 1, no comment lines; the record beside the tables holds what a comment would.

    The hardware repository reads a vendored table with a plain csv.DictReader over the whole
    file: a leading comment would become the header and no column would be found.
    """
    text = stored(name)
    listed = rows(text)
    entry = record()["tables"][name]

    assert "#" not in text and "\r" not in text and text.endswith("\n")
    assert listed and {"x_m", "y_m", "z_m"} <= set(listed[0])
    assert all(float(row["x_m"]) == float(row["x_m"]) for row in listed), "every x_m is a number"
    assert list(listed[0]) == entry["columns"] == text.splitlines()[0].split(",")
    assert len(listed) == entry["rows"]
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == entry["sha256"]
    assert entry["content"] == list(export.TABLE_NOTES[name])


def test_the_record_of_the_tables_says_how_to_read_them() -> None:
    stored_record = record()

    assert list(stored_record["tables"]) == list(export.GEOMETRY_FILES)
    assert stored_record["frame"] == export.FRAME and "z = 0 is the skin" in export.FRAME
    assert "column header" in stored_record["reading"]
    assert stored_record["basis_sha256"] == tables()["basis_sha256"], "one run wrote tables and record"


def test_the_exports_are_what_the_model_gives_for_the_basis_in_force() -> None:
    """Geometry byte for byte; the numbers of the table within 1e-6.

    Exports computed for an earlier issue of the design basis fail here: the
    hardware repository vendors this folder and checks only hashes, so a stale
    coil or gradient plane must not sit under a green gate. The step that
    re-issues the basis writes them again with the command they name.
    """
    assert for_the_basis_in_force(), (
        "the exports were computed for an earlier issue of the design basis: run " + export.COMMAND
    )
    for name, text in export.geometry().items():
        assert stored(name) == text, f"{name}: run {export.COMMAND}"
    table = tables()
    assert table["basis_id"] == basis.basis_id()
    assert table["method"] == head.method_in_force().name
    assert table["depth_m"] == list(basis.value("plate_depth_m"))
    assert list(table["cassettes"]) == [h.plate.name for h in ref.cassettes().values()]
    for n, built in ref.cassettes().items():
        computed = dict(stations=export._plain(list(ref.operating_points(n))))
        found = export.differences(
            dict(stations=table["cassettes"][built.plate.name]["stations"]), computed
        )
        assert not found, found[:5]
    first = table["cassettes"][ref.cassettes()[ref.first_build()].plate.name]
    assert set(first["variants"]) == set(ref.cassettes()[ref.first_build()].variants())
    for variant, exported in first["variants"].items():
        computed_rows = export._plain(list(ref.operating_points(ref.first_build(), variant)))
        assert export.differences(exported, computed_rows) == [], variant
    board = table["gradient_board"]
    for layer in ("gx", "gy"):
        assert board[layer]["efficiency_T_per_m_per_A"] == pytest.approx(
            ref.cassettes()[ref.first_build()].gradients.efficiency(layer, table["depth_m"]), rel=1e-9
        )


def test_the_plate_file_lists_every_cube_of_every_cassette() -> None:
    listed = rows(export.plate_blocks_csv())
    heads = ref.cassettes()

    assert len(listed) == sum(h.plate.cube_count for h in heads.values())
    assert {row["cassette"] for row in listed} == {h.plate.name for h in heads.values()}
    first = [row for row in listed if row["cassette"] == heads[ref.first_build()].plate.name]
    assert len(first) == basis.value("plate_cube_count")
    assert {float(row["edge_m"]) for row in first} == {basis.value("plate_cube_edge_m")}
    assert {float(row["polarisation_x_T"]) for row in first} == {basis.value("plate_remanence_T")}
    assert {float(row["polarisation_y_T"]) + float(row["polarisation_z_T"]) for row in first} == {0.0}
    assert sorted({int(row["index_along_b0"]) for row in first}) == list(range(8))
    z = sorted({float(row["z_m"]) for row in first})
    assert z == [pytest.approx(-basis.value("plate_face_to_skin_m") - basis.value("plate_cube_edge_m") / 2)]
    xs = sorted({float(row["x_m"]) for row in first})
    assert xs[1] - xs[0] == pytest.approx(basis.value("plate_pitch_m"), rel=1e-8)


def test_the_coil_file_lists_the_turns_and_the_shield() -> None:
    text = export.rf_coil_turns_csv()
    listed = rows(text)

    assert len(listed) == basis.value("coil_turns_count")
    assert float(listed[0]["radius_m"]) == pytest.approx(basis.value("coil_radius_inner_m"))
    assert float(listed[-1]["radius_m"]) == pytest.approx(basis.value("coil_radius_outer_m"))
    assert {float(row["z_m"]) for row in listed} == {-basis.value("coil_wire_centre_to_skin_m")}
    assert {row["sense"] for row in listed} == {"+1"}
    shield = -basis.value("coil_wire_centre_to_skin_m") - basis.value("rf_shield_behind_coil_m")
    written = yaml.safe_load(export.geometry_record(export.geometry_tables()))
    assert written["rf_shield_front_z_m"] == pytest.approx(shield, rel=1e-8, abs=0)
    assert "#" not in text, "a table holds no comment: the plane of the shield is in the record"


def test_the_gradient_file_holds_both_layers_turn_by_turn() -> None:
    listed = rows(export.gradient_paths_csv())
    board = head.Head.from_basis().gradients

    assert {row["layer"] for row in listed} == {"gx", "gy"}
    assert len(listed) == 5 * (len(board.turns("gx")) + len(board.turns("gy")))
    for layer in ("gx", "gy"):
        z = sorted({float(row["z_m"]) for row in listed if row["layer"] == layer})
        assert z == [pytest.approx(board.plane_m(layer), rel=1e-8)]
    one = [row for row in listed if (row["layer"], row["section"], row["turn"]) == ("gy", "2", "3")]
    assert [row["vertex"] for row in one] == ["0", "1", "2", "3", "4"]
    assert (one[0]["x_m"], one[0]["y_m"]) == (one[4]["x_m"], one[4]["y_m"])


def test_differences_are_found_and_rounding_is_not() -> None:
    a = dict(x=[1.0, 2.0], name="a", inner=dict(n=3, none=None))

    assert export.differences(a, dict(x=[1.0 + 1e-9, 2.0], name="a", inner=dict(n=3, none=None))) == []
    assert export.differences(a, dict(x=[1.01, 2.0], name="b", inner=dict(n=4, none=None), more=1)) == [
        "/more: only in one of the two", "/x[0]: 1.0 against 1.01", "/name: 'a' against 'b'",
        "/inner/n: 3 against 4",
    ]
    assert export.differences(dict(x=[1.0]), dict(x=[1.0, 2.0])) == ["/x: 1 entries against 2"]
    assert export.differences(dict(x=True), dict(x=1)) == ["/x: True against 1"]


def test_the_check_command_reports_a_stale_export(tmp_path, monkeypatch, capsys) -> None:
    """--check on a tree whose geometry is as generated and whose table is missing."""
    folder = tmp_path / export.FOLDER
    for name, text in export.geometry().items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    (folder / export.GEOMETRY_FILES[1]).write_text("turn,x_m\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(export, "repository", lambda: tmp_path)

    assert export.main(["--check"]) == 1
    printed = capsys.readouterr()
    assert "2 difference(s)" in printed.out
    assert "rf_coil_turns.csv: differs" in printed.err and "head_tables.yaml: missing" in printed.err
    monkeypatch.setattr(export, "repository", lambda: None)
    assert export.main(["--check"]) == 2


def test_the_table_is_rendered_as_plain_yaml() -> None:
    import numpy as np

    text = export.render_tables(export._plain(dict(a=np.float64(1.5), b=(np.int64(2), [3.0]), c=dict(d=None))))

    assert yaml.safe_load(text) == dict(a=1.5, b=[2, [3.0]], c=dict(d=None))
    assert text.startswith("# Operating-point tables")


# ── assembling and writing, without computing the head again ──────────────────


@pytest.fixture
def points_from_the_committed_table(monkeypatch):
    """Head.operating_points answers from the committed table: these tests are about assembly and files."""
    committed = tables()["cassettes"]

    def from_the_table(self, fine=True, tank=True, **limits):
        arguments = dict(limits)
        if not fine:
            arguments["fine"] = False
        if not tank:
            arguments["tank"] = False
        cassette = committed[self.plate.name]
        if not arguments:
            return cassette["stations"]
        name = next(name for name, wanted in self.variants().items() if wanted == arguments)
        return cassette["variants"][name]

    monkeypatch.setattr(head.Head, "operating_points", from_the_table)
    return committed


def test_the_table_of_a_head_is_its_stations_and_on_request_its_variants(points_from_the_committed_table) -> None:
    built = head.Head.from_basis()
    plain, full = built.table(), built.table(variants=True)

    assert set(plain) == {"basis_id", "method", "cassette", "magnet_mass_kg", "stations"}
    assert plain["cassette"] == built.plate.name and plain["basis_id"] == basis.basis_id()
    assert plain["magnet_mass_kg"] == built.plate.mass_kg
    assert len(plain["stations"]) == len(basis.value("plate_depth_m"))
    assert list(full["variants"]) == list(built.variants())
    assert all(len(rows) == len(plain["stations"]) for rows in full["variants"].values())
    assert full["variants"]["damping_10us"] != full["variants"]["damping_30us"]


def test_only_the_cassette_of_the_first_build_carries_variants(points_from_the_committed_table) -> None:
    found = export.cassette_tables()

    assert list(found) == [h.plate.name for h in head.cassettes().values()]
    with_variants = [name for name, table in found.items() if "variants" in table]
    assert with_variants == [head.Head.from_basis().plate.name]


def test_write_then_check_round_trips_and_a_changed_number_is_found(
    points_from_the_committed_table, tmp_path, monkeypatch, capsys
) -> None:
    (tmp_path / export.FOLDER).mkdir(parents=True)
    monkeypatch.setattr(export, "repository", lambda: tmp_path)

    assert export.main(["--write"]) == 0
    assert capsys.readouterr().out.count("wrote exports/hardware/") == 5
    for name, text in export.geometry().items():
        assert (tmp_path / export.FOLDER / name).read_text(encoding="utf-8") == text
    written = tmp_path / export.FOLDER / export.TABLES_FILE
    assert b"\r" not in written.read_bytes()
    table = yaml.safe_load(written.read_text(encoding="utf-8"))
    assert table["basis_sha256"] == basis.sha256() and table["generated_by"] == export.COMMAND
    assert set(table["gradient_board"]) == {"gx", "gy"}
    assert export.main(["--check"]) == 0
    assert "current" in capsys.readouterr().out

    first = next(iter(table["cassettes"].values()))
    first["stations"][1]["snr_per_root_second"] *= 1.001
    written.write_text(export.render_tables(table), encoding="utf-8", newline="\n")
    assert export.main(["--check"]) == 1
    assert "stations[1]/snr_per_root_second" in capsys.readouterr().err
    assert export.repository() == tmp_path
    monkeypatch.undo()
    assert export.repository() == ref.REPO
