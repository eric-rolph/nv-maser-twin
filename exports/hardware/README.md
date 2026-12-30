# Exports for the hardware repository

The hardware repository (nv-maser-hardware) takes two things from this one, and nothing else:

1. the design basis, `docs/design-basis/design_basis.yaml`, which it vendors unedited with its
   SHA-256 (`python -m hwcheck spec vendor`, interface IF-12 of the design basis);
2. this folder, which it vendors as a whole with one SHA-256 per file
   (`python -m hwcheck spec vendor-exports --from <twin>/exports/hardware --commit <hash>`) and
   reads through its loader `hwcheck.exports` (`read_csv`, `load_yaml`).

Nothing flows the other way except files that a study copies into its own inputs folder with the
hardware commit and a hash.

```text
exports/hardware/
  predictions/<ITEM>.yaml     what a validation item predicts for the bench tests, per requirement
  geometry/*.csv              tables a generator draws from: block lists, turn radii, wire paths
  tables/*.csv                look-up tables the firmware or a procedure uses
  reference_circuits/         netlists the board generators are compared with
  firmware/                   protocol description and test vectors
  sequences/                  pulse sequences as the console runs them
```

Rules for a file here:

- It is **generated** by a command of this repository, named in its header, from the design basis
  and from committed records. It is never edited by hand; a conflict is resolved by running the
  command again.
- It carries the `basis_id` and the SHA-256 of the design basis it was computed for, and the item
  and record it comes from.
- A **CSV table starts with its column header and holds no comment lines**: the loader of the
  hardware repository reads it with a plain `csv.DictReader`, for which a leading comment would
  be the header. What a header comment would say (command, `basis_id`, hash of the basis, frame,
  meaning of the columns) stands in a YAML record beside the tables, with the SHA-256 of each.
- Units are SI, in the column or key name, as in the design basis.
- Every number is from a model. A file here must not say or suggest that anything was built or
  measured; it is what a measurement will be compared with.
- Text files are UTF-8 with LF line endings; a large binary file does not belong here.

The package that owns a validation item writes the files for that item.

Exported so far (the imaging head, package twin-imaging-core, which owns no validation item: its
files come from the calculator `nv_maser.imaging`; the two YAML files name the command):

| file | content | written by |
|---|---|---|
| `geometry/plate_blocks.csv` | every cube of the three cassettes: centre, edge, polarisation | `python -m nv_maser.imaging.export --write` |
| `geometry/rf_coil_turns.csv` | turns of the RF coil and the plane of its shield | the same |
| `geometry/gradient_paths.csv` | wire paths of the gradient board, layer by layer | the same |
| `geometry/head_geometry.yaml` | record of the three tables: command, basis, frame, columns, hash of each table, plane of the RF shield | the same |
| `predictions/head_tables.yaml` | operating points of section 8.1 of the design basis for the three cassettes; gradient efficiencies | the same |

`python -m nv_maser.imaging.export --check` exits 1 when one of them is not what the model gives
for the design basis in force, and `tests/imaging/test_export.py` fails; after a re-issue of the
basis the command is run again.
