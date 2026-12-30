"""The configuration is declared in nv_maser.settings and published by nv_maser.config.

``config.py`` held every section in one file of 1,500 lines, so every work
package that touched a setting edited the same file. The sections now live in
five modules that different packages own; ``nv_maser.config`` stays the one
public import path.
"""
from __future__ import annotations

import importlib

import pytest
from pydantic import BaseModel, ValidationError

import nv_maser.config as public
from nv_maser import basis, settings
from nv_maser.config import SimConfig
from nv_maser.settings import basis_field, basis_keys

# Every name config.py defined before it was split, private helper included.
OLD_NAMES = (
    "ModelArchitecture", "StrictModel", "SETTINGS_CONFLICT", "settings_conflict",
    "GridConfig", "FieldConfig", "HalbachConfig", "DisturbanceConfig", "CoilConfig",
    "NVConfig", "MaserConfig", "CavityConfig", "OpticalPumpConfig", "SignalChainConfig",
    "ModelConfig", "_split_sizes", "TrainingConfig", "FeedbackConfig", "ThermalConfig",
    "VizConfig", "MaxwellBlochConfig", "SpectralConfig", "DipolarConfig",
    "SingleSidedMagnetConfig", "SurfaceCoilConfig", "SusceptibilityConfig",
    "DepthProfileConfig", "CalibrationConfig", "SimConfig",
)
# Which module declares which section of SimConfig: the file a package edits.
MODULE_OF_SECTION = {
    "grid": "shell", "viz": "shell",
    "field": "control", "disturbance": "control", "coils": "control", "model": "control",
    "training": "control", "feedback": "control", "calibration": "control",
    "halbach": "maser", "nv": "maser", "maser": "maser", "cavity": "maser",
    "optical_pump": "maser", "maxwell_bloch": "maser", "spectral": "maser",
    "dipolar": "maser", "thermal": "maser",
    "signal_chain": "receive",
    "single_sided_magnet": "imaging", "surface_coil": "imaging",
    "susceptibility": "imaging", "depth_profile": "imaging",
}


@pytest.mark.parametrize("name", OLD_NAMES)
def test_every_old_name_is_importable_from_nv_maser_config(name):
    assert hasattr(public, name), f"nv_maser.config lost {name}"
    module = importlib.import_module("nv_maser.settings")
    declared = [
        getattr(importlib.import_module(f"nv_maser.settings.{part}"), name)
        for part in ("shell", "control", "maser", "receive", "imaging")
        if name in vars(importlib.import_module(f"nv_maser.settings.{part}"))
    ] or [getattr(module, name)]
    assert all(getattr(public, name) is item for item in declared), (
        f"nv_maser.config.{name} is a second object, not the one the settings declare"
    )


def test_the_public_module_lists_its_public_names():
    assert set(public.__all__) == {name for name in OLD_NAMES if not name.startswith("_")}
    assert sorted(public.__all__) == list(public.__all__), "keep __all__ sorted"


def test_every_section_is_declared_in_the_module_that_owns_it():
    sections = {
        name: info.annotation
        for name, info in SimConfig.model_fields.items()
        if isinstance(info.annotation, type) and issubclass(info.annotation, BaseModel)
    }
    assert set(sections) == set(MODULE_OF_SECTION), "a section was added: give it a module"
    for name, model in sections.items():
        assert model.__module__ == f"nv_maser.settings.{MODULE_OF_SECTION[name]}", name
    assert SimConfig.__module__ == "nv_maser.settings"
    assert {m for m in MODULE_OF_SECTION.values()} == {
        "shell", "control", "maser", "receive", "imaging"
    }


def test_the_split_modules_do_not_import_the_public_module():
    """`nv_maser.config` imports the settings; the other way round would be a cycle."""
    import ast
    from pathlib import Path

    folder = Path(settings.__file__).parent
    for path in sorted(folder.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                target = "." * node.level + (node.module or "")
                assert target not in ("..config", "nv_maser.config"), path.name


class TestDesignNumbersNameTheirBasisKey:
    """The convention for a configuration field that is a design number.

    ``basis_field("plate_cube_edge_m", ...)`` takes the default from the design
    basis and records the key in the field's ``json_schema_extra``, so that a
    test can prove that no such default is a second copy. No field of
    ``SimConfig`` uses it yet; the packages that own the sections move their
    design numbers over, section by section.
    """

    @staticmethod
    def _keys():
        loaded = basis.load()
        number = next(k for k, v in loaded.items() if isinstance(v, float))
        stations = next(k for k, v in loaded.items() if isinstance(v, tuple))
        return number, stations

    def test_the_default_is_the_value_of_the_basis(self):
        number, stations = self._keys()

        class Head(settings.StrictModel):
            edge: float = basis_field(number, gt=0, description="a design number")
            depths: list[float] = basis_field(stations)
            free: int = 3

        head = Head()
        assert head.edge == basis.value(number)
        assert head.depths == list(basis.value(stations))
        assert Head.model_fields["edge"].description == "a design number"
        assert basis_keys(Head) == {"edge": number, "depths": stations}
        # Each instance gets its own list.
        head.depths.append(1.0)
        assert Head().depths == list(basis.value(stations))
        # The key is published in the JSON schema, the bound still applies.
        assert Head.model_json_schema()["properties"]["edge"]["basis_key"] == number
        with pytest.raises(ValidationError):
            Head(edge=-1.0)

    def test_an_unknown_key_fails_where_the_field_is_declared(self):
        with pytest.raises(basis.BasisError, match="no parameter 'no_such_key'"):
            basis_field("no_such_key")

    def test_nested_sections_are_reported_with_dotted_names(self):
        number, _ = self._keys()

        class Part(settings.StrictModel):
            edge: float = basis_field(number)

        class Whole(settings.StrictModel):
            part: Part = Part()
            other: int = 1

        assert basis_keys(Whole) == {"part.edge": number}

    def test_no_default_of_simconfig_is_a_second_copy(self):
        """REQ-TWN-001: every field that names a key has exactly that key's value."""
        named = basis_keys(SimConfig)
        defaults = SimConfig().model_dump()
        for dotted, key in named.items():
            node = defaults
            for part in dotted.split("."):
                node = node[part]
            assert node == basis.default(key), f"{dotted} differs from {key}"
