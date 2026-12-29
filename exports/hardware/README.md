# Exports for the hardware repository

The hardware repository (nv-maser-hardware) takes two things from this one, and nothing else:

1. the design basis, `docs/design-basis/design_basis.yaml`, which it vendors unedited with its
   SHA-256 (`python -m hwcheck spec vendor`, interface IF-12 of the design basis);
2. this folder, which it will vendor as a whole with one SHA-256 per file. The command for that
   (planned as `python -m hwcheck spec vendor-exports --from <twin>/exports/hardware --commit <hash>`)
   belongs to the hardware package hw-foundation and does not exist on the hardware integration
   branch yet; only `spec vendor` does.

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
- Units are SI, in the column or key name, as in the design basis.
- Every number is from a model. A file here must not say or suggest that anything was built or
  measured; it is what a measurement will be compared with.
- Text files are UTF-8 with LF line endings; a large binary file does not belong here.

The package that owns a validation item writes the files for that item. Nothing has been exported
yet: this file describes the folder and is its only content.
