"""Loading and layering of the simulation configuration.

One mechanism serves the command line, the scripts and the API server.
Layers, from lowest to highest precedence:

1. the built-in defaults declared in :mod:`nv_maser.config` (``SimConfig()``);
2. a YAML file: ``--config PATH``, else the file named by the
   ``NV_MASER_CONFIG`` environment variable;
3. environment overrides ``NV_MASER__<SECTION>__<KEY>=<value>``, for example
   ``NV_MASER__TRAINING__EPOCHS=5`` (``NV_MASER__DEVICE=cpu`` for a top-level
   key). The value is read as a YAML scalar, so ``5``, ``true``, ``null`` and
   ``[16, 32]`` mean what they mean in a config file;
4. command-line flags, but only the ones that were actually given.

A file or variable changes only the keys it names. All layers are validated
together; a failure raises :class:`ConfigError`, whose message names every
offending key, its value and the layer it came from. Unknown keys are errors
in every layer, never ignored.

``config/default.yaml`` is not a layer. It is a generated listing of layer 1
(see :func:`render_default_yaml`); the program does not read it.
"""
from __future__ import annotations

import copy
import difflib
import os
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from .config import SETTINGS_CONFLICT, SimConfig

ENV_CONFIG_FILE = "NV_MASER_CONFIG"
ENV_OVERRIDE_PREFIX = "NV_MASER__"

_DEFAULT_ORIGIN = "built-in default"


class ConfigError(ValueError):
    """The configuration could not be loaded or is invalid."""


@dataclass(frozen=True)
class LoadedConfig:
    """A validated configuration plus where its non-default values came from."""

    config: SimConfig
    origins: Mapping[str, str] = field(default_factory=dict)
    """Dotted key (``training.epochs``) -> the layer that set it."""

    def origin(self, dotted_key: str) -> str:
        """The layer that set *dotted_key*, or ``'built-in default'``."""
        return _origin_of(dotted_key, self.origins)

    def is_explicit(self, dotted_key: str) -> bool:
        """True when a file, a variable or a flag set *dotted_key*."""
        return self.origin(dotted_key) != _DEFAULT_ORIGIN


# ── Layers ───────────────────────────────────────────────────────────────────


def read_config_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read one YAML config file. An empty file is an empty override."""
    file = Path(path)
    try:
        # Explicit UTF-8: config files contain non-ASCII units and the Windows
        # locale default (cp1252) cannot decode them.
        text = file.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {file}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"cannot read config file {file}: {exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{file} is not valid YAML: {exc}") from exc
    if data is None:  # empty file, or comments only
        return {}
    if not isinstance(data, dict):
        raise ConfigError(
            f"{file}: the top level must be a mapping of sections "
            f"(grid:, training:, ...), not a {type(data).__name__}"
        )
    return data


def _parse_env_value(raw: str) -> Any:
    if raw == "":
        return ""
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def env_overrides(
    environ: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Collect ``NV_MASER__SECTION__KEY`` variables.

    Returns the nested overrides and, per dotted key, the variable that set
    it. Names are matched case-insensitively because Windows upper-cases
    environment variable names.
    """
    environ = os.environ if environ is None else environ
    overrides: dict[str, Any] = {}
    origins: dict[str, str] = {}
    for name in sorted(environ):
        if not name.upper().startswith(ENV_OVERRIDE_PREFIX):
            continue
        parts = name[len(ENV_OVERRIDE_PREFIX):].lower().split("__")
        if not all(parts):
            raise ConfigError(
                f"environment variable {name}: expected "
                f"{ENV_OVERRIDE_PREFIX}<SECTION>__<KEY> or {ENV_OVERRIDE_PREFIX}<KEY>"
            )
        node = overrides
        for part in parts[:-1]:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise ConfigError(
                    f"environment variable {name} conflicts with another "
                    f"{ENV_OVERRIDE_PREFIX}* variable that sets {part!r} directly"
                )
            node = child
        if isinstance(node.get(parts[-1]), dict):
            raise ConfigError(
                f"environment variable {name} conflicts with another "
                f"{ENV_OVERRIDE_PREFIX}* variable that sets a key below it"
            )
        node[parts[-1]] = _parse_env_value(environ[name])
        origins[".".join(parts)] = f"environment variable {name}"
    return overrides, origins


def _apply_layer(
    target: dict[str, Any],
    layer: Mapping[Any, Any],
    origin: str | Mapping[str, str],
    origins: dict[str, str],
    prefix: str = "",
) -> None:
    """Deep-merge *layer* into *target*, recording where each key came from."""
    for key, value in layer.items():
        dotted = f"{prefix}{key}"
        current = target.get(key)
        if isinstance(current, dict):
            if value is None:
                # "training:" with every key commented out: nothing to change.
                continue
            if isinstance(value, Mapping):
                _apply_layer(current, value, origin, origins, prefix=f"{dotted}.")
                continue
        target[key] = copy.deepcopy(value)
        label = origin if isinstance(origin, str) else _origin_of(dotted, origin)
        origins[dotted] = label


def _origin_of(dotted_key: str, origins: Mapping[str, str]) -> str:
    """Origin of the key itself, else of the closest enclosing key."""
    parts = dotted_key.split(".")
    while parts:
        label = origins.get(".".join(parts))
        if label is not None:
            return label
        parts.pop()
    return _DEFAULT_ORIGIN


# ── Validation ───────────────────────────────────────────────────────────────


def _model_at(path: tuple[Any, ...]) -> type[BaseModel] | None:
    """The config model that owns the keys below *path*, if any."""
    model: type[BaseModel] = SimConfig
    for part in path:
        info = model.model_fields.get(part) if isinstance(part, str) else None
        annotation = info.annotation if info is not None else None
        if not (isinstance(annotation, type) and issubclass(annotation, BaseModel)):
            return None
        model = annotation
    return model


def _describe_error(error: Mapping[str, Any], origins: Mapping[str, str]) -> str:
    if error["type"] == SETTINGS_CONFLICT:
        # Several keys are wrong together: name each with its own origin.
        context = error["ctx"]
        section = context["section"]
        named = " and ".join(
            f"{section}.{key} = {value!r} ({_origin_of(f'{section}.{key}', origins)})"
            for key, value in context["settings"].items()
        )
        return f"{named}: {context['problem']}"
    loc = tuple(error["loc"])
    dotted = ".".join(str(part) for part in loc) or "(top level)"
    where = _origin_of(dotted, origins)
    if error["type"] == "extra_forbidden":
        owner = _model_at(loc[:-1])
        known = sorted(owner.model_fields) if owner is not None else []
        close = difflib.get_close_matches(str(loc[-1]), known, n=1) if loc else []
        hint = f"; did you mean {close[0]!r}?" if close else ""
        return f"{dotted} ({where}): unknown key{hint}"
    return f"{dotted} = {error.get('input')!r} ({where}): {error['msg']}"


def validate_config(
    values: Mapping[str, Any], origins: Mapping[str, str] | None = None
) -> SimConfig:
    """Build a ``SimConfig`` from *values*, or raise a readable ConfigError."""
    try:
        return SimConfig.model_validate(dict(values))
    except ValidationError as exc:
        errors = exc.errors(include_url=False)
        details = "\n".join(
            f"  {_describe_error(error, origins or {})}" for error in errors
        )
        count = len(errors)
        noun = "setting" if count == 1 else "settings"
        raise ConfigError(f"{count} invalid {noun}:\n{details}") from exc


def merge_config(base: SimConfig, overrides: Mapping[str, Any] | None) -> SimConfig:
    """Return *base* with *overrides* deep-merged in, validated as a whole.

    Only the keys present in *overrides* change, at any nesting depth, and
    *base* itself is left untouched.
    """
    merged = base.model_dump()
    origins: dict[str, str] = {}
    _apply_layer(merged, overrides or {}, "override", origins)
    return validate_config(merged, origins)


def load_config(
    config_path: str | os.PathLike[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
    cli_origins: Mapping[str, str] | None = None,
) -> LoadedConfig:
    """Resolve the configuration from all layers (see the module docstring).

    Args:
        config_path: the ``--config`` value; ``None`` falls back to the
            ``NV_MASER_CONFIG`` variable, and to no file when that is unset.
        environ: environment to read; defaults to ``os.environ``.
        cli_overrides: nested overrides from flags that were given.
        cli_origins: dotted key -> flag name, for error messages.
    """
    environ = os.environ if environ is None else environ
    merged = SimConfig().model_dump()
    origins: dict[str, str] = {}

    path_label = "--config"
    if config_path is None:
        config_path = environ.get(ENV_CONFIG_FILE) or None
        path_label = ENV_CONFIG_FILE
    if config_path is not None:
        file_values = read_config_file(config_path)
        _apply_layer(merged, file_values, f"{path_label} {config_path}", origins)

    env_values, env_origins = env_overrides(environ)
    _apply_layer(merged, env_values, env_origins, origins)

    if cli_overrides:
        _apply_layer(merged, cli_overrides, cli_origins or "command line", origins)

    return LoadedConfig(config=validate_config(merged, origins), origins=origins)


# ── config/default.yaml ──────────────────────────────────────────────────────

DEFAULT_YAML_COMMAND = (
    "python -m nv_maser config --defaults --output config/default.yaml"
)

_DEFAULT_YAML_HEADER = f"""\
# NV Maser Digital Twin: every setting with its built-in default.
#
# GENERATED from src/nv_maser/config.py. Do not edit by hand; regenerate with
#   {DEFAULT_YAML_COMMAND}
# A test fails when this file and the code disagree.
#
# The program does not read this file: it starts from the same defaults,
# built in. Copy the keys you want to change into a file of your own and
# pass it with --config (or NV_MASER_CONFIG):
#   python -m nv_maser --config my_config.yaml train
# Only the keys in your file change. Unknown keys are rejected.
#
# Precedence, lowest to highest: built-in defaults, config file,
# NV_MASER__SECTION__KEY environment variables, command-line flags.
"""


def _yaml_scalar(value: Any) -> str:
    """One value in YAML flow style, exactly as ``yaml.safe_load`` reads it."""
    text = yaml.safe_dump(
        value, default_flow_style=True, allow_unicode=True, width=10**6
    )
    text = text.strip()
    if text.endswith("\n..."):  # document-end marker after a bare scalar
        text = text[: -len("\n...")].rstrip()
    return text


def _comment(text: str, indent: str) -> list[str]:
    prefix = f"{indent}# "
    wrapped = textwrap.wrap(
        " ".join(text.split()),
        width=88,
        initial_indent=prefix,
        subsequent_indent=prefix,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return wrapped


def render_default_yaml() -> str:
    """The text of ``config/default.yaml``: all defaults, with descriptions.

    Deterministic and platform-independent (LF line endings, UTF-8 when
    written), so the stored file can be compared byte for byte.
    """
    defaults = SimConfig()
    data = defaults.model_dump(mode="json")
    lines = _DEFAULT_YAML_HEADER.splitlines()
    for name, info in SimConfig.model_fields.items():
        lines.append("")
        section = getattr(defaults, name)
        if not isinstance(section, BaseModel):
            if info.description:
                lines.extend(_comment(info.description, ""))
            lines.append(f"{name}: {_yaml_scalar(data[name])}")
            continue
        summary = (type(section).__doc__ or "").strip().splitlines()
        if summary:
            lines.extend(_comment(summary[0], ""))
        lines.append(f"{name}:")
        for key, sub in type(section).model_fields.items():
            if sub.description:
                lines.extend(_comment(sub.description, "  "))
            lines.append(f"  {key}: {_yaml_scalar(data[name][key])}")
    return "\n".join(lines) + "\n"


def write_default_yaml(path: str | os.PathLike[str]) -> Path:
    """Write :func:`render_default_yaml` to *path* (UTF-8, LF)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_default_yaml())
    return target


def dump_config_yaml(config: SimConfig) -> str:
    """A plain YAML dump of *config* that ``read_config_file`` reads back."""
    return yaml.safe_dump(
        config.model_dump(mode="json"),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=None,
        width=10**6,
    )
