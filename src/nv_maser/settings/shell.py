"""Settings of the engineering shell: the strict base model, the grid and the plots.

Also the two helpers every other settings module uses: :func:`settings_conflict`
for values that are wrong together, and :func:`basis_field` for a field that
is a design number.
"""
from __future__ import annotations

from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field
from pydantic_core import PydanticCustomError

from .. import basis


class StrictModel(BaseModel):
    """Base for all config models: nothing invalid gets in, by any route.

    ``extra="forbid"``: a typo in a YAML override (``epoch`` instead of
    ``epochs``) raises instead of being silently ignored.

    ``validate_assignment=True``: ``config.section.key = value`` is checked
    and coerced exactly like a value read from a file, so an attribute
    assignment can no longer leave a plain ``str`` where an enum is declared
    (the cause of the ``--arch`` crash) or a value outside its bounds.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


SETTINGS_CONFLICT: Final = "settings_conflict"


def settings_conflict(
    section: str, settings: dict[str, Any], problem: str
) -> PydanticCustomError:
    """An error about settings that are each valid and wrong together.

    The message names every key with its value. The context carries them one
    by one, so that :mod:`nv_maser.config_loader` can add where each value
    came from (a file, a variable, a flag or the built-in default).
    """
    named = " and ".join(f"{section}.{key} = {value!r}" for key, value in settings.items())
    return PydanticCustomError(
        SETTINGS_CONFLICT,
        "{named}: {problem}",
        {"named": named, "problem": problem, "section": section, "settings": dict(settings)},
    )


class GridConfig(StrictModel):
    """Spatial grid parameters."""

    size: int = Field(64, ge=2, description="Grid points per axis (size × size)")
    physical_extent_mm: float = Field(10.0, description="Physical size of grid in mm")
    active_zone_fraction: float = Field(
        0.6,
        ge=0.1,
        le=1.0,
        description=(
            "Fraction of grid considered the 'active zone' for loss calc. "
            "0.6 means the central 60% of each axis."
        ),
    )


class VizConfig(StrictModel):
    """Visualization parameters."""

    update_interval_ms: int = Field(
        50, description="Dashboard refresh interval in ms"
    )
    colormap: str = Field("RdBu_r", description="Matplotlib/PyQtGraph colormap name")
    show_coil_positions: bool = Field(True)
    field_range_tesla: tuple[float, float] = Field(
        (0.045, 0.055),
        description="Color scale range for field heatmaps",
    )


def basis_field(key: str, **field_arguments: Any) -> Any:
    """A field whose default is the parameter *key* of the design basis.

    The key is recorded in the field's ``json_schema_extra`` as ``basis_key``:
    that is the convention by which a design number in the configuration says
    where it comes from (:func:`basis_keys` lists them, and a test compares
    each default with the basis). Further arguments go to ``pydantic.Field``
    (``description``, ``gt``, ...). An unknown key fails here, at import.
    """
    basis.value(key)  # raises BasisError with the close names
    extra = dict(field_arguments.pop("json_schema_extra", None) or {})
    extra["basis_key"] = key
    return Field(
        default_factory=lambda: basis.default(key), json_schema_extra=extra, **field_arguments
    )


def basis_keys(model: type[BaseModel], prefix: str = "") -> dict[str, str]:
    """Dotted field name -> basis key, for every field of *model* that names one."""
    found: dict[str, str] = {}
    for name, info in model.model_fields.items():
        extra = info.json_schema_extra
        if isinstance(extra, dict) and isinstance(extra.get("basis_key"), str):
            found[f"{prefix}{name}"] = str(extra["basis_key"])
        annotation = info.annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            found.update(basis_keys(annotation, prefix=f"{prefix}{name}."))
    return found
