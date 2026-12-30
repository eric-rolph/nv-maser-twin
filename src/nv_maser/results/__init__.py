"""Records of the validation items, their checker and the manifest.

Every simulation of the design basis (S01 to S26) has one runner,
``studies/validation/<ITEM>_<name>/run.py``, and one record, ``results.json``
beside it: the solver and its validation against a closed form or a
published case, the hashes of what went in, and one row per requirement with
value, limit, comparison and verdict.

    python -m nv_maser.results run S22 [--quick]    run the study of an item
    python -m nv_maser.results check [S22 ...]      exit 1 unless the records are current and sound
    python -m nv_maser.results build [--write]      the manifest over all items and requirements
    python -m nv_maser.results verify               what is proven, what is open and who owns it

``studies/validation/vp.py`` and ``collect.py`` are thin shims over this
package, so a study written against them runs unchanged. Nothing recorded
here has been built or measured: every value is from a model.
"""
from __future__ import annotations

from .checker import (
    BLOCKING,
    REQUIRED_FIELDS,
    Problem,
    Study,
    check,
    find_runner,
    load_basis,
    read_study,
    record_paths,
)
from .manifest import build, read_owners, table, verify
from .manifest import write as write_manifest
from .record import (
    BASIS_RELATIVE_PATH,
    COMPARISONS,
    SCHEMA_VERSION,
    STUDIES,
    Record,
    ResultsError,
    basis,
    basis_path,
    basis_sha256,
    file_sha256,
    judge,
    plain,
    repo_root,
)

__all__ = [
    "BASIS_RELATIVE_PATH",
    "BLOCKING",
    "COMPARISONS",
    "REQUIRED_FIELDS",
    "SCHEMA_VERSION",
    "STUDIES",
    "Problem",
    "Record",
    "ResultsError",
    "Study",
    "basis",
    "basis_path",
    "basis_sha256",
    "build",
    "check",
    "file_sha256",
    "find_runner",
    "judge",
    "load_basis",
    "plain",
    "read_owners",
    "read_study",
    "record_paths",
    "repo_root",
    "table",
    "verify",
    "write_manifest",
]
