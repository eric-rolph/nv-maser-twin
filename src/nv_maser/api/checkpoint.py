"""Read a training checkpoint and rebuild the controller it holds.

A checkpoint written by ``Trainer`` carries a ``meta`` record describing the
network it was trained as. The server builds the controller from that record
instead of from its own defaults, so a checkpoint trained with another
architecture, grid or coil count loads, and a setting that contradicts the
checkpoint is reported instead of producing a ``load_state_dict`` traceback.
"""
from __future__ import annotations

import hashlib
import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from pydantic import ValidationError

from ..config import ModelConfig, SimConfig
from ..model.controller import build_controller


class CheckpointError(RuntimeError):
    """The checkpoint is unreadable or does not fit the configuration."""


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    sha256: str
    state_dict: dict[str, torch.Tensor]
    meta: dict[str, Any]


def read_checkpoint(path: str | Path) -> Checkpoint:
    """Load *path* once and hash exactly the bytes that were loaded."""
    file = Path(path)
    try:
        data = file.read_bytes()
    except OSError as exc:
        raise CheckpointError(f"cannot read checkpoint {file}: {exc}") from exc
    try:
        saved = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception as exc:  # torch raises several unrelated types here
        raise CheckpointError(f"{file} is not a loadable checkpoint: {exc}") from exc

    # Training checkpoints wrap the weights under "model_state"; a bare
    # state dict (older exports) is accepted too.
    meta: dict[str, Any] = {}
    state = saved
    if isinstance(saved, dict) and "model_state" in saved:
        state = saved["model_state"]
        if isinstance(saved.get("meta"), dict):
            meta = dict(saved["meta"])
    if not isinstance(state, dict) or not all(
        isinstance(value, torch.Tensor) for value in state.values()
    ):
        raise CheckpointError(f"{file} does not contain a model state dict")
    return Checkpoint(
        path=file,
        sha256=hashlib.sha256(data).hexdigest(),
        state_dict=state,
        meta=meta,
    )


def _meta_settings(meta: dict[str, Any], path: Path) -> dict[str, Any]:
    """The controller-defining settings recorded in *meta*, by dotted key."""
    settings: dict[str, Any] = {}
    model = meta.get("model")
    if isinstance(model, dict):
        try:
            recorded = ModelConfig.model_validate(model)
        except ValidationError as exc:
            raise CheckpointError(
                f"{path}: the recorded model settings are invalid: {exc}"
            ) from exc
        for key in ModelConfig.model_fields:
            settings[f"model.{key}"] = getattr(recorded, key)
    elif meta.get("arch") not in (None, "unknown"):
        settings["model.architecture"] = meta["arch"]
    if meta.get("grid_size") is not None:
        settings["grid.size"] = meta["grid_size"]
    if meta.get("num_coils") is not None:
        settings["coils.num_coils"] = meta["num_coils"]
    if meta.get("max_current_amps") is not None:
        settings["coils.max_current_amps"] = meta["max_current_amps"]
    return settings


def config_for_checkpoint(
    config: SimConfig,
    checkpoint: Checkpoint,
    is_explicit: Callable[[str], bool] = lambda dotted_key: False,
) -> SimConfig:
    """Return a copy of *config* that describes the checkpoint's controller.

    Settings recorded in the checkpoint replace built-in defaults. A setting
    the operator chose explicitly (``is_explicit``) that disagrees with the
    checkpoint is an error: serving a 16-coil model to an 8-coil rig must not
    be decided silently in either direction.
    """
    adapted = config.model_copy(deep=True)
    conflicts: list[str] = []
    for dotted, recorded in _meta_settings(checkpoint.meta, checkpoint.path).items():
        section_name, key = dotted.split(".")
        section = getattr(adapted, section_name)
        try:
            candidate = type(section).model_validate(
                {**section.model_dump(), key: recorded}
            )
        except ValidationError as exc:
            raise CheckpointError(
                f"{checkpoint.path}: recorded {dotted}={recorded!r} is invalid: {exc}"
            ) from exc
        configured, wanted = getattr(section, key), getattr(candidate, key)
        if configured == wanted:
            continue
        if is_explicit(dotted):
            conflicts.append(
                f"{dotted}: configured {_plain(configured)!r}, "
                f"checkpoint was trained with {_plain(wanted)!r}"
            )
            continue
        setattr(section, key, wanted)
    if conflicts:
        raise CheckpointError(
            f"{checkpoint.path} does not match the configuration:\n  "
            + "\n  ".join(conflicts)
            + "\nRemove these settings to use the checkpoint's own values, "
            "or point to a checkpoint trained with them."
        )
    return adapted


def _plain(value: Any) -> Any:
    return getattr(value, "value", value)


def build_controller_for(config: SimConfig, checkpoint: Checkpoint | None) -> torch.nn.Module:
    """Build the controller for *config*; load *checkpoint* into it if given."""
    model = build_controller(config.grid.size, config.model, config.coils)
    if checkpoint is not None:
        try:
            model.load_state_dict(checkpoint.state_dict)
        except RuntimeError as exc:
            first_line = str(exc).strip().splitlines()
            detail = " ".join(line.strip() for line in first_line[:2])
            recorded = "" if checkpoint.meta else (
                " It records no settings, so pass the configuration it was "
                "trained with (--config or NV_MASER_CONFIG)."
            )
            raise CheckpointError(
                f"{checkpoint.path} does not fit the configured controller "
                f"(architecture {config.model.architecture.value}, grid "
                f"{config.grid.size}, {config.coils.num_coils} coils): {detail}"
                f"{recorded}"
            ) from exc
    model.eval()
    return model
