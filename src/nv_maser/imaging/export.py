"""Exports of the imaging head for the hardware repository.

Five files under ``exports/hardware/`` (layout and rules: its README)::

    geometry/plate_blocks.csv       every cube of the three cassettes: centre, edge, polarisation
    geometry/rf_coil_turns.csv      the turns of the RF coil: centre, radius, sense
    geometry/gradient_paths.csv     the wire paths of the gradient board, layer by layer
    geometry/head_geometry.yaml     the record of the three tables: command, basis, frame,
                                    what each table and column is, the plane of the RF shield
    predictions/head_tables.yaml    the operating-point table of section 8.1 for the three
                                    cassettes, and the gradient efficiencies

    python -m nv_maser.imaging.export --write    # compute and write the five files
    python -m nv_maser.imaging.export --check    # exit 1 if a file is not what --write would write

``--write`` takes about two minutes on two threads: the tables are a protocol
search per station, cassette and variant. The geometry files are checked
exactly; the numbers of the table within 1e-6, because they depend on the
versions of the numerical libraries in their last digits.

A CSV table starts with its column header and holds no comment lines: the
hardware repository reads it with a plain ``csv.DictReader``
(``hwcheck.exports.read_csv``). The two YAML files name this command, the
``basis_id`` and the SHA-256 of the design basis the files were computed for;
``head_geometry.yaml`` does so for the three tables, with the SHA-256 of each.
Every number is from a model: these are the values a measurement will be
compared with, not measurements.
"""
from __future__ import annotations

import argparse
import sys
import hashlib
from pathlib import Path
from typing import Any

import yaml

from nv_maser import basis

from . import head as head_module
from .gradients import LAYERS, efficiency_key

COMMAND = "python -m nv_maser.imaging.export --write"
FOLDER = "exports/hardware"
GEOMETRY_FILES = (
    "geometry/plate_blocks.csv",
    "geometry/rf_coil_turns.csv",
    "geometry/gradient_paths.csv",
)
GEOMETRY_RECORD = "geometry/head_geometry.yaml"
TABLES_FILE = "predictions/head_tables.yaml"
FRAME = "x along B0, y across, z depth; z = 0 is the skin, z < 0 is inside the head. Units in the column names."
#: Relative tolerance of ``--check`` on the numbers of the table.
TABLE_TOLERANCE = 1e-6


def _number(value: float) -> str:
    return f"{value:.9g}"


#: What each geometry table is, for the record beside them.
TABLE_NOTES: dict[str, tuple[str, ...]] = {
    "geometry/plate_blocks.csv": (
        "Cubes of the imaging magnet: the cassette of the first build and the drop-in cassettes of the same frame.",
        "Ideal cubes at the nominal pitch; the plate as built is the validation item S01.",
    ),
    "geometry/rf_coil_turns.csv": (
        "Turns of the RF coil: circular turns with their axis along z, as the field model takes the wound spiral.",
        "sense: +1 is counter-clockwise seen from the tissue side for a positive current.",
        "The front of the copper foil behind the coil is rf_shield_front_z_m of this record.",
    ),
    "geometry/gradient_paths.csv": (
        "Wire paths of the gradient board: one closed rectangular turn per (layer, section, turn).",
        "The vertices run the way a positive current flows; vertex 4 repeats vertex 0.",
        "gx: dBx/dx, anti-parallel pair; gy: dBx/dy, quadrupole. Each coil has a copper layer to itself.",
        "The series connection from turn to turn and the vias are for the board layout.",
    ),
}


def plate_blocks_csv() -> str:
    rows = [
        "cassette,cube,index_along_b0,index_across,index_deep,x_m,y_m,z_m,edge_m,"
        "polarisation_x_T,polarisation_y_T,polarisation_z_T"
    ]
    for h in head_module.cassettes().values():
        plate = h.plate
        for index, block in enumerate(plate.blocks()):
            rest, k = divmod(index, plate.cubes_deep)
            i, j = divmod(rest, plate.cubes_across)
            rows.append(
                ",".join(
                    [plate.name, str(index), str(i), str(j), str(k)]
                    + [_number(v) for v in block.position_m]
                    + [_number(block.dimension_m[0])]
                    + [_number(v) for v in block.polarisation_T]
                )
            )
    return "\n".join(rows) + "\n"


def rf_coil_turns_csv() -> str:
    coil = head_module.rf_coil()
    wire = coil.wire[1]
    rows = ["turn,x_m,y_m,z_m,radius_m,sense,wire_diameter_m"]
    for number, (x, y, z, radius, sense) in enumerate(coil.turns):
        rows.append(
            ",".join([str(number)] + [_number(v) for v in (x, y, z, radius)] + [f"{sense:+.0f}", _number(wire)])
        )
    return "\n".join(rows) + "\n"


def gradient_paths_csv() -> str:
    board = head_module.Head.from_basis().gradients
    rows = ["layer,section,turn,vertex,x_m,y_m,z_m"]
    for layer in LAYERS:
        for turn in board.turns(layer):
            for number, vertex in enumerate(turn.vertices_m):
                rows.append(
                    ",".join(
                        [layer, str(turn.section), str(turn.turn), str(number)]
                        + [_number(v) for v in vertex]
                    )
                )
    return "\n".join(rows) + "\n"


def geometry_tables() -> dict[str, str]:
    """The three CSV tables, by their path below ``exports/hardware/``."""
    return dict(zip(GEOMETRY_FILES, (plate_blocks_csv(), rf_coil_turns_csv(), gradient_paths_csv())))


def geometry_record(tables: dict[str, str]) -> str:
    """``geometry/head_geometry.yaml``: where the tables come from and how to read them."""
    shield = head_module.rf_coil().shield_z
    record: dict[str, Any] = dict(
        generated_by=COMMAND,
        basis_id=basis.basis_id(),
        basis_sha256=basis.sha256(),
        evidence="model (nv_maser.imaging); nothing was built or measured",
        frame=FRAME,
        reading=(
            "Line 1 of every table is its column header and there are no comment lines: "
            "csv.DictReader reads a table as it is. Numbers have nine significant digits."
        ),
        rf_shield_front_z_m=None if shield is None else float(_number(shield)),
        tables={
            name: dict(
                content=list(TABLE_NOTES[name]),
                columns=text.split("\n", 1)[0].split(","),
                rows=text.count("\n") - 1,
                sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            )
            for name, text in tables.items()
        },
    )
    head = (
        "# Record of the geometry tables of the imaging head: where they come from and how to read them.\n"
        f"# GENERATED by `{COMMAND}`; do not edit.\n"
        "# Every number is from a model; nothing was built or measured.\n"
    )
    return head + yaml.safe_dump(record, sort_keys=False, default_flow_style=False, width=110)


def geometry() -> dict[str, str]:
    """The geometry files, tables and their record, by their path below ``exports/hardware/``."""
    tables = geometry_tables()
    return {**tables, GEOMETRY_RECORD: geometry_record(tables)}


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def cassette_tables() -> dict[str, dict[str, Any]]:
    """``Head.table()`` of every cassette, by its name; variants for the cassette of the first build.

    This is the part that takes time: a protocol search per station, cassette and variant.
    """
    tables = {}
    for number, built in enumerate(head_module.cassettes().values()):
        tables[built.plate.name] = built.table(variants=number == 0)
    return tables


def head_tables(tables: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """The content of ``predictions/head_tables.yaml``; *tables* default to :func:`cassette_tables`."""
    first = head_module.Head.from_basis()
    board, depths = first.gradients, list(first.depths_m)
    out: dict[str, Any] = dict(
        generated_by=COMMAND,
        basis_id=basis.basis_id(),
        basis_sha256=basis.sha256(),
        evidence="model (nv_maser.imaging); nothing was built or measured",
        method=head_module.method_in_force().name,
        predicts_for=["T-V2", "T-V4", "T-V5", "T-V8", "T-V9"],
        note=(
            "Operating points of section 8.1 of the design basis for the three cassettes: one "
            "frequency per depth station, passive ring-down, pulse length chosen on the product "
            "of the calculator's SNR and the tank-shape factor. SI units in the key names. "
            "Variants are given for the cassette of the first build."
        ),
        depth_m=depths,
        gradient_board={
            layer: dict(
                plane_z_m=board.plane_m(layer),
                efficiency_T_per_m_per_A=board.efficiency(layer, depths),
                basis_key=efficiency_key(layer),
            )
            for layer in LAYERS
        },
        cassettes=cassette_tables() if tables is None else tables,
    )
    return _plain(out)


def render_tables(tables: dict[str, Any]) -> str:
    head = (
        "# Operating-point tables of the imaging head (section 8.1 of the design basis).\n"
        f"# GENERATED by `{COMMAND}`; do not edit.\n"
        "# Every number is from a model; nothing was built or measured.\n"
    )
    return head + yaml.safe_dump(tables, sort_keys=False, default_flow_style=None, width=110)


def differences(a: Any, b: Any, tolerance: float = TABLE_TOLERANCE, path: str = "") -> list[str]:
    """Where two tables differ: numbers by more than *tolerance*, everything else at all."""
    if isinstance(a, dict) and isinstance(b, dict):
        found = [f"{path}/{key}: only in one of the two" for key in sorted(set(a) ^ set(b))]
        for key in a:
            if key in b:
                found += differences(a[key], b[key], tolerance, f"{path}/{key}")
        return found
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: {len(a)} entries against {len(b)}"]
        found = []
        for number, (x, y) in enumerate(zip(a, b)):
            found += differences(x, y, tolerance, f"{path}[{number}]")
        return found
    if isinstance(a, bool) or isinstance(b, bool):
        same = a is b
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        same = a == b or abs(a - b) <= tolerance * max(abs(a), abs(b))
    else:
        same = a == b
    return [] if same else [f"{path}: {a!r} against {b!r}"]


def repository() -> Path | None:
    """The source tree this package runs from, if there is one."""
    for parent in Path(__file__).resolve().parents:
        if (parent / FOLDER).is_dir() and (parent / "pyproject.toml").is_file():
            return parent
    return None


def stale(root: Path, tables: dict[str, dict[str, Any]] | None = None) -> list[str]:
    """What ``--write`` would change under *root*; empty when the exports are current."""
    folder = root / FOLDER
    problems = []
    for name, text in geometry().items():
        file = folder / name
        if not file.is_file():
            problems.append(f"{name}: missing")
        elif file.read_text(encoding="utf-8") != text:
            problems.append(f"{name}: differs from what the model gives")
    table_file = folder / TABLES_FILE
    if not table_file.is_file():
        problems.append(f"{TABLES_FILE}: missing")
    else:
        stored = yaml.safe_load(table_file.read_text(encoding="utf-8"))
        problems += [f"{TABLES_FILE}{d}" for d in differences(stored, head_tables(tables))]
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="compute and write the five files")
    group.add_argument("--check", action="store_true", help="exit 1 if a file is not current")
    args = parser.parse_args(argv)
    root = repository()
    if root is None:
        print(f"no source tree found: {FOLDER} is not above this package", file=sys.stderr)
        return 2
    if args.check:
        problems = stale(root)
        for problem in problems[:40]:
            print(problem, file=sys.stderr)
        print(f"{len(problems)} difference(s)" if problems else "the exports of the imaging head are current")
        return 1 if problems else 0
    folder = root / FOLDER
    files = dict(geometry())
    files[TABLES_FILE] = render_tables(head_tables())
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {FOLDER}/{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
