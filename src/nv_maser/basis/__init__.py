"""The design basis: the twin's one source of design numbers.

``docs/design-basis/design_basis.yaml`` holds every design number of the
device with its unit in the key name, the requirements (``REQ-...``) and the
validation plan (``S01`` ..., ``T-V1`` ...). Code reads them here and nowhere
else::

    from nv_maser import basis

    edge = basis.value("plate_cube_edge_m")            # metres
    stations = basis.value("plate_depth_m")            # a tuple, one entry per depth station
    limit = basis.requirement("REQ-PLT-001").limit("plate_mass_max_kg")
    item = basis.validation("S22")                     # .what, .method, .compute, .proves

A configuration field that is a design number takes its default from
:func:`default` and names its key (``nv_maser.settings.basis_field``). A
number typed into code needs a test that ties it to its key.

Command line::

    python -m nv_maser.basis show [KEY | REQ-XXX-nnn | Snn | T-Vn]
    python -m nv_maser.basis check       # the file is consistent with itself; both copies agree
    python -m nv_maser.basis sync        # renew the package copy from docs/design-basis/

Nothing in the design basis has been built or measured: every value is from
literature or a model, as the file itself says.
"""
from __future__ import annotations

from typing import Any

from ._loader import (
    PACKAGE_COPY,
    SOURCE_RELATIVE_PATH,
    Basis,
    BasisError,
    Requirement,
    ValidationItem,
    Value,
    check,
    lf_sha256,
    load,
    source_copy,
    sync,
)

__all__ = [
    "PACKAGE_COPY",
    "SOURCE_RELATIVE_PATH",
    "Basis",
    "BasisError",
    "Requirement",
    "ValidationItem",
    "Value",
    "basis_id",
    "check",
    "default",
    "lf_sha256",
    "load",
    "requirement",
    "sha256",
    "source_copy",
    "sync",
    "validation",
    "value",
]


def value(key: str) -> Value:
    """The parameter *key* in SI units; a list of the file is a tuple."""
    return load()[key]


def default(key: str) -> Any:
    """The parameter *key* as the default of a configuration field (a new list each call)."""
    return load().default(key)


def requirement(identifier: str) -> Requirement:
    """The requirement ``REQ-XXX-nnn`` with the typed values of the keys it names."""
    return load().requirement(identifier)


def validation(identifier: str) -> ValidationItem:
    """The validation item ``Snn`` (simulation) or ``T-Vn`` / ``T-Mn`` (bench test)."""
    return load().validation_item(identifier)


def sha256() -> str:
    """SHA-256 of the design basis with LF line endings: its identity in every record."""
    return load().sha256


def basis_id() -> str:
    """The identifier the basis gives itself (the key ``basis_id``)."""
    return load().basis_id
