"""The configuration mechanism: layers, precedence, validation, defaults file.

Covers nv_maser.config_loader and the way nv_maser.main uses it. No test here
depends on a physics default value; they compare against ``SimConfig()``.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from nv_maser.config import ModelArchitecture, SimConfig, TrainingConfig
from nv_maser.config_loader import (
    DEFAULT_YAML_COMMAND,
    ConfigError,
    dump_config_yaml,
    env_overrides,
    load_config,
    merge_config,
    read_config_file,
    render_default_yaml,
)
from nv_maser.main import build_parser, main

REPO = Path(__file__).resolve().parent.parent
DEFAULT_YAML = REPO / "config" / "default.yaml"


def _write(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8", newline="\n")
    return str(path)


def _run_main(monkeypatch, *argv: str) -> SimConfig:
    """Run the CLI with the command handlers replaced; return the config they got."""
    captured: dict[str, SimConfig] = {}
    monkeypatch.setattr(
        "nv_maser.main.cmd_train", lambda config: captured.setdefault("config", config)
    )
    main(list(argv))
    return captured["config"]


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch, tmp_path):
    """No NV_MASER configuration variable of the developer leaks into a test.

    Every test also runs in an empty directory: several call the real
    command line with settings it must reject, and if one ever got through,
    `train` would write its checkpoint and its run database where it stands.
    """
    import os

    for name in list(os.environ):
        if name.upper().startswith(("NV_MASER__", "NV_MASER_CONFIG")):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


# ── config/default.yaml cannot drift from the code ─────────────────────────


class TestDefaultYaml:
    def test_file_is_the_generated_listing_of_the_code_defaults(self):
        stored = DEFAULT_YAML.read_text(encoding="utf-8")
        assert stored == render_default_yaml(), (
            "config/default.yaml no longer matches the defaults in "
            f"src/nv_maser/settings/. Regenerate it:\n  {DEFAULT_YAML_COMMAND}"
        )

    def test_file_has_lf_line_endings(self):
        assert b"\r" not in DEFAULT_YAML.read_bytes()

    def test_loading_the_file_gives_exactly_the_code_defaults(self):
        assert load_config(DEFAULT_YAML, environ={}).config == SimConfig()

    def test_file_lists_every_setting(self):
        """A new field cannot be added to the code without appearing here."""
        listed = yaml.safe_load(DEFAULT_YAML.read_text(encoding="utf-8"))
        defaults = SimConfig()
        missing = []
        for name in SimConfig.model_fields:
            value = getattr(defaults, name)
            if not isinstance(value, BaseModel):
                if name not in listed:
                    missing.append(name)
                continue
            for key in type(value).model_fields:
                if key not in (listed.get(name) or {}):
                    missing.append(f"{name}.{key}")
        assert not missing, f"not listed in config/default.yaml: {missing}"

    def test_rendering_is_deterministic(self):
        assert render_default_yaml() == render_default_yaml()

    def test_cli_writes_the_same_text(self, tmp_path):
        out = tmp_path / "defaults.yaml"
        main(["config", "--defaults", "--output", str(out)])
        assert out.read_bytes() == DEFAULT_YAML.read_bytes()

    def test_commands_shown_in_the_header_are_accepted_by_the_cli(self):
        """The old header showed a command that argparse rejected (exit 2)."""
        commands = [
            line.lstrip("# ").strip()
            for line in DEFAULT_YAML.read_text(encoding="utf-8").splitlines()
            if line.startswith("#") and "python -m nv_maser" in line
        ]
        assert len(commands) >= 2, "the header should show how to use the file"
        for command in commands:
            # Parsing only: a SystemExit here means the CLI rejects the line.
            build_parser().parse_args(command.split()[3:])


# ── Precedence: defaults < file < environment < flags ──────────────────────


class TestPrecedence:
    def test_defaults_when_nothing_is_given(self):
        loaded = load_config(environ={})
        assert loaded.config == SimConfig()
        assert loaded.origins == {}

    def test_file_overrides_defaults(self, tmp_path):
        path = _write(tmp_path / "c.yaml", "training:\n  epochs: 7\n")
        loaded = load_config(path, environ={})
        assert loaded.config.training.epochs == 7
        assert loaded.config.training.batch_size == SimConfig().training.batch_size
        assert loaded.is_explicit("training.epochs")
        assert not loaded.is_explicit("training.batch_size")

    def test_environment_overrides_file(self, tmp_path):
        path = _write(tmp_path / "c.yaml", "training:\n  epochs: 7\n  batch_size: 8\n")
        loaded = load_config(path, environ={"NV_MASER__TRAINING__EPOCHS": "9"})
        assert loaded.config.training.epochs == 9
        assert loaded.config.training.batch_size == 8
        assert loaded.origin("training.epochs") == (
            "environment variable NV_MASER__TRAINING__EPOCHS"
        )

    def test_flags_override_environment_and_file(self, tmp_path):
        path = _write(tmp_path / "c.yaml", "training:\n  epochs: 7\n")
        loaded = load_config(
            path,
            environ={"NV_MASER__TRAINING__EPOCHS": "9"},
            cli_overrides={"training": {"epochs": 11}},
            cli_origins={"training.epochs": "--epochs"},
        )
        assert loaded.config.training.epochs == 11
        assert loaded.origin("training.epochs") == "--epochs"

    def test_config_variable_names_the_file(self, tmp_path):
        path = _write(tmp_path / "env.yaml", "training:\n  epochs: 5\n")
        loaded = load_config(environ={"NV_MASER_CONFIG": path})
        assert loaded.config.training.epochs == 5
        assert "NV_MASER_CONFIG" in loaded.origin("training.epochs")

    def test_config_flag_beats_config_variable(self, tmp_path):
        from_env = _write(tmp_path / "env.yaml", "training:\n  epochs: 5\n")
        from_flag = _write(tmp_path / "flag.yaml", "training:\n  batch_size: 4\n")
        loaded = load_config(from_flag, environ={"NV_MASER_CONFIG": from_env})
        assert loaded.config.training.batch_size == 4
        assert loaded.config.training.epochs == SimConfig().training.epochs

    def test_whole_chain_through_the_command_line(self, tmp_path, monkeypatch):
        path = _write(
            tmp_path / "c.yaml",
            "device: cpu\ntraining:\n  epochs: 7\n  batch_size: 8\n  num_samples: 40\n",
        )
        monkeypatch.setenv("NV_MASER__TRAINING__BATCH_SIZE", "16")
        monkeypatch.setenv("NV_MASER__TRAINING__NUM_SAMPLES", "60")
        config = _run_main(monkeypatch, "--config", path, "--samples", "80", "train")
        assert config.device == "cpu"  # file only
        assert config.training.epochs == 7  # file only
        assert config.training.batch_size == 16  # environment over file
        assert config.training.num_samples == 80  # flag over environment
        assert config.training.learning_rate == SimConfig().training.learning_rate


# ── Command-line flags ─────────────────────────────────────────────────────


class TestCommandLineFlags:
    def test_yaml_device_is_not_overwritten_by_the_flag_default(self, tmp_path, monkeypatch):
        """``device: cpu`` in the file used to become 'auto' on every run."""
        path = _write(tmp_path / "c.yaml", "device: cpu\n")
        assert _run_main(monkeypatch, "--config", path, "train").device == "cpu"

    def test_device_flag_overrides_the_file(self, tmp_path, monkeypatch):
        path = _write(tmp_path / "c.yaml", "device: cpu\n")
        config = _run_main(monkeypatch, "--config", path, "--device", "cuda", "train")
        assert config.device == "cuda"

    def test_arch_flag_becomes_the_enum(self, monkeypatch):
        config = _run_main(monkeypatch, "--arch", "lstm", "train")
        assert config.model.architecture is ModelArchitecture.LSTM

    def test_flags_are_accepted_after_the_command(self, tmp_path, monkeypatch):
        """The form the old default.yaml header showed, which argparse rejected."""
        path = _write(tmp_path / "c.yaml", "training:\n  batch_size: 8\n")
        config = _run_main(
            monkeypatch, "train", "--config", path, "--epochs", "3", "--arch", "mlp"
        )
        assert config.training.batch_size == 8
        assert config.training.epochs == 3
        assert config.model.architecture is ModelArchitecture.MLP

    def test_flag_before_the_command_survives(self, monkeypatch):
        config = _run_main(monkeypatch, "--epochs", "4", "train")
        assert config.training.epochs == 4

    def test_flag_after_the_command_wins_when_given_twice(self, monkeypatch):
        config = _run_main(monkeypatch, "--epochs", "4", "train", "--epochs", "6")
        assert config.training.epochs == 6

    @pytest.mark.parametrize(
        ("flag", "key"),
        [("--epochs", "training.epochs"), ("--samples", "training.num_samples")],
    )
    def test_zero_is_rejected_instead_of_ignored(self, flag, key, monkeypatch, capsys):
        """``--epochs 0`` was falsy, so the flag was silently dropped."""
        with pytest.raises(SystemExit) as excinfo:
            _run_main(monkeypatch, flag, "0", "train")
        assert excinfo.value.code == 1
        err = capsys.readouterr().err
        assert key in err and flag in err


# ── Files ──────────────────────────────────────────────────────────────────


class TestConfigFiles:
    @pytest.mark.parametrize("text", ["", "# nothing but a comment\n", "\n\n", "---\n"])
    def test_empty_file_changes_nothing(self, text, tmp_path, monkeypatch):
        """An empty or comment-only file raised AttributeError."""
        path = _write(tmp_path / "empty.yaml", text)
        assert _run_main(monkeypatch, "--config", path, "train") == SimConfig()

    def test_section_with_every_key_commented_out_changes_nothing(self, tmp_path):
        path = _write(tmp_path / "c.yaml", "training:\n  # epochs: 3\ngrid:\n")
        assert load_config(path, environ={}).config == SimConfig()

    def test_non_ascii_content_is_read_as_utf8(self, tmp_path):
        path = _write(tmp_path / "c.yaml", "# Γ, μ, ⟨111⟩\nviz:\n  colormap: viridis\n")
        assert load_config(path, environ={}).config.viz.colormap == "viridis"

    def test_missing_file_is_a_config_error(self, tmp_path):
        with pytest.raises(ConfigError, match="config file not found"):
            read_config_file(tmp_path / "nope.yaml")

    def test_top_level_list_is_a_config_error(self, tmp_path):
        path = _write(tmp_path / "list.yaml", "- training\n- grid\n")
        with pytest.raises(ConfigError, match="top level must be a mapping"):
            read_config_file(path)

    def test_broken_yaml_is_a_config_error(self, tmp_path):
        path = _write(tmp_path / "bad.yaml", "training: [1, 2\n")
        with pytest.raises(ConfigError, match="not valid YAML"):
            read_config_file(path)

    def test_missing_file_exits_with_code_1_and_a_message(self, tmp_path, capsys):
        with pytest.raises(SystemExit) as excinfo:
            main(["--config", str(tmp_path / "nope.yaml"), "train"])
        assert excinfo.value.code == 1
        assert "config file not found" in capsys.readouterr().err


# ── Validation errors name the key ─────────────────────────────────────────


# Every value below was accepted without complaint before.
INVALID_VALUES = [
    ("grid", "size", 0),
    ("grid", "size", -4),
    ("training", "batch_size", 0),
    ("training", "val_split", 1.5),
    ("field", "b0_tesla", -1),
    (None, "device", "gpu0"),
    ("model", "activation", "relu6x"),
    ("training", "loss_type", "phys"),
    ("training", "lr_scheduler", "cosin"),
]


class TestValidation:
    @pytest.mark.parametrize(("section", "key", "value"), INVALID_VALUES)
    def test_invalid_value_is_rejected_and_named(self, section, key, value, tmp_path):
        data = {key: value} if section is None else {section: {key: value}}
        path = tmp_path / "bad.yaml"
        _write(path, yaml.safe_dump(data))
        dotted = key if section is None else f"{section}.{key}"
        with pytest.raises(ConfigError) as excinfo:
            load_config(path, environ={})
        message = str(excinfo.value)
        assert dotted in message  # the key
        assert repr(value) in message  # the offending value
        assert "bad.yaml" in message  # where it came from

    @pytest.mark.parametrize(("section", "key", "value"), INVALID_VALUES)
    def test_invalid_assignment_is_rejected(self, section, key, value):
        """Attribute assignment goes through the same validation as a file."""
        config = SimConfig()
        target = config if section is None else getattr(config, section)
        with pytest.raises(ValidationError):
            setattr(target, key, value)

    def test_assignment_coerces_like_a_file_does(self):
        config = SimConfig()
        config.model.architecture = "mlp"
        assert config.model.architecture is ModelArchitecture.MLP

    def test_assignment_to_an_unknown_key_is_rejected(self):
        with pytest.raises(ValueError):
            SimConfig().training.epoch = 3

    def test_every_problem_is_reported_at_once(self, tmp_path):
        path = _write(
            tmp_path / "bad.yaml",
            "grid:\n  size: 0\ntraining:\n  lr_scheduler: cosin\n  val_split: 1.5\n",
        )
        with pytest.raises(ConfigError) as excinfo:
            load_config(path, environ={})
        message = str(excinfo.value)
        assert message.startswith("3 invalid settings")
        for dotted in ("grid.size", "training.lr_scheduler", "training.val_split"):
            assert dotted in message

    def test_unknown_key_is_rejected_with_a_suggestion(self, tmp_path):
        path = _write(tmp_path / "typo.yaml", "training:\n  epoch: 3\n")
        with pytest.raises(ConfigError) as excinfo:
            load_config(path, environ={})
        message = str(excinfo.value)
        assert "training.epoch" in message
        assert "unknown key" in message
        assert "did you mean 'epochs'" in message

    def test_unknown_section_is_rejected(self, tmp_path):
        path = _write(tmp_path / "typo.yaml", "trainning:\n  epochs: 3\n")
        with pytest.raises(ConfigError, match="trainning.*unknown key.*'training'"):
            load_config(path, environ={})

    def test_scalar_where_a_section_belongs_is_rejected(self, tmp_path):
        path = _write(tmp_path / "bad.yaml", "training: 5\n")
        with pytest.raises(ConfigError, match="training = 5"):
            load_config(path, environ={})

    def test_cli_reports_the_key_and_exits_with_code_1(self, tmp_path, capsys):
        path = _write(tmp_path / "bad.yaml", "training:\n  lr_scheduler: cosin\n")
        with pytest.raises(SystemExit) as excinfo:
            main(["--config", path, "train"])
        assert excinfo.value.code == 1
        err = capsys.readouterr().err
        assert "training.lr_scheduler" in err and "'cosin'" in err

    def test_invalid_flag_value_names_the_flag(self, capsys):
        with pytest.raises(SystemExit) as excinfo:
            main(["--device", "gpu0", "train"])
        assert excinfo.value.code == 1
        err = capsys.readouterr().err
        assert "device = 'gpu0'" in err and "--device" in err


# ── Settings that are valid alone and wrong together ───────────────────────


# (num_samples, val_split). Training keeps int(num_samples * val_split)
# samples for validation and learns from the rest.
EMPTY_SPLITS = [(5, 0.1), (1, 0.1), (9, 0.1), (32, 0.001), (1, 0.5), (3, 0.3)]
USABLE_SPLITS = [(10, 0.1), (2, 0.5), (32, 0.04), (5, 0.2), (3, 0.34), (10_000, 0.0001)]


class TestSampleCountAndValidationSplit:
    """`--samples 5` passed validation, and `train` died with ZeroDivisionError.

    Each value is within its own bounds. Together they leave the validation
    set empty, which no single-key bound can express.
    """

    @pytest.mark.parametrize(("samples", "split"), EMPTY_SPLITS)
    def test_an_empty_set_is_rejected_and_both_keys_are_named(self, samples, split, tmp_path):
        path = _write(
            tmp_path / "tiny.yaml",
            f"training:\n  num_samples: {samples}\n  val_split: {split}\n",
        )
        with pytest.raises(ConfigError) as excinfo:
            load_config(path, environ={})
        message = str(excinfo.value)
        assert message.startswith("1 invalid setting:")
        assert f"training.num_samples = {samples} (--config" in message
        assert f"training.val_split = {split} (--config" in message
        assert "0 samples for validation" in message

    @pytest.mark.parametrize(("samples", "split"), USABLE_SPLITS)
    def test_the_smallest_usable_splits_are_accepted(self, samples, split):
        config = merge_config(
            SimConfig(), {"training": {"num_samples": samples, "val_split": split}}
        )
        training, validation = config.training.split_sizes()
        assert training >= 1 and validation >= 1
        assert training + validation == samples

    @staticmethod
    def _training_must_not_start(monkeypatch) -> None:
        def started(config):
            raise AssertionError("train started with settings it cannot use")

        monkeypatch.setattr("nv_maser.main.cmd_train", started)

    def test_each_value_is_reported_with_where_it_came_from(self, monkeypatch, capsys):
        """`--samples 5 train` with the default validation split."""
        self._training_must_not_start(monkeypatch)
        default_split = SimConfig().training.val_split
        with pytest.raises(SystemExit) as excinfo:
            main(["--device", "cpu", "--epochs", "1", "--samples", "5", "train"])
        assert excinfo.value.code == 1
        err = capsys.readouterr().err
        assert "training.num_samples = 5 (--samples)" in err
        assert f"training.val_split = {default_split!r} (built-in default)" in err

    def test_a_variable_and_a_flag_are_both_named(self, monkeypatch, capsys):
        self._training_must_not_start(monkeypatch)
        monkeypatch.setenv("NV_MASER__TRAINING__VAL_SPLIT", "0.001")
        with pytest.raises(SystemExit) as excinfo:
            main(["--samples", "32", "train"])
        assert excinfo.value.code == 1
        err = capsys.readouterr().err
        assert "training.num_samples = 32 (--samples)" in err
        assert (
            "training.val_split = 0.001 (environment variable NV_MASER__TRAINING__VAL_SPLIT)"
            in err
        )

    def test_assignment_is_refused_and_the_old_value_stays(self):
        config = SimConfig()
        before = config.training.num_samples
        with pytest.raises(ValidationError) as excinfo:
            config.training.num_samples = 5
        message = str(excinfo.value)
        assert "training.num_samples = 5" in message and "training.val_split" in message
        assert config.training.num_samples == before

        # The fraction first, then the count: every step is a usable pair.
        config.training.val_split = 0.5
        config.training.num_samples = 5
        assert config.training.split_sizes() == (3, 2)
        with pytest.raises(ValidationError):
            config.training.val_split = 0.1
        assert config.training.val_split == 0.5

    def test_direct_construction_is_checked(self):
        with pytest.raises(ValidationError, match="training.num_samples = 5"):
            TrainingConfig(num_samples=5)
        with pytest.raises(ValidationError, match="training.val_split = 1e-05"):
            SimConfig(training={"val_split": 0.00001})
        assert TrainingConfig(num_samples=5, val_split=0.5).split_sizes() == (3, 2)

    def test_a_value_that_is_invalid_alone_is_reported_once(self, tmp_path):
        """Out of bounds is one error, not also a conflict with the other key."""
        path = _write(tmp_path / "bad.yaml", "training:\n  num_samples: 0\n")
        with pytest.raises(ConfigError) as excinfo:
            load_config(path, environ={})
        message = str(excinfo.value)
        assert message.startswith("1 invalid setting:")
        assert "training.num_samples = 0" in message
        assert "validation" not in message

    def test_the_defaults_are_a_usable_pair(self):
        training, validation = SimConfig().training.split_sizes()
        assert training >= 1 and validation >= 1

    @pytest.mark.parametrize("key", ["num_samples", "val_split"])
    def test_the_check_does_not_depend_on_the_order_of_the_two_fields(self, key):
        """It runs in whichever field is validated second, also for a default.

        Only the later of the two needs `validate_default` today; both carry
        it so that moving a field cannot switch the check off unnoticed.
        """
        assert TrainingConfig.model_fields[key].validate_default is True


# ── Environment overrides ──────────────────────────────────────────────────


class TestEnvironmentOverrides:
    def test_values_are_read_as_yaml_scalars(self):
        loaded = load_config(
            environ={
                "NV_MASER__DEVICE": "cpu",
                "NV_MASER__TRAINING__EPOCHS": "3",
                "NV_MASER__TRAINING__LEARNING_RATE": "1e-4",
                "NV_MASER__HALBACH__ENABLED": "true",
                "NV_MASER__HALBACH__SEED": "7",
                "NV_MASER__MODEL__CNN_CHANNELS": "[8, 16]",
                "NV_MASER__MODEL__ARCHITECTURE": "lstm",
            }
        )
        config = loaded.config
        assert config.device == "cpu"
        assert config.training.epochs == 3
        assert config.training.learning_rate == pytest.approx(1e-4)
        assert config.halbach.enabled is True
        assert config.halbach.seed == 7
        assert config.model.cnn_channels == [8, 16]
        assert config.model.architecture is ModelArchitecture.LSTM

    def test_names_are_case_insensitive(self):
        """Windows upper-cases variable names; other systems keep the case."""
        overrides, _ = env_overrides({"nv_maser__training__epochs": "3"})
        assert overrides == {"training": {"epochs": 3}}

    def test_unrelated_variables_are_ignored(self):
        overrides, origins = env_overrides(
            {"NV_MASER_API_KEY": "k", "PATH": "x", "NV_MASER_CONFIG": "c.yaml"}
        )
        assert overrides == {} and origins == {}

    def test_unknown_key_names_the_variable(self):
        with pytest.raises(ConfigError) as excinfo:
            load_config(environ={"NV_MASER__TRAINING__EPOCH": "3"})
        message = str(excinfo.value)
        assert "training.epoch" in message
        assert "NV_MASER__TRAINING__EPOCH" in message

    def test_invalid_value_names_the_variable(self):
        with pytest.raises(ConfigError) as excinfo:
            load_config(environ={"NV_MASER__GRID__SIZE": "big"})
        message = str(excinfo.value)
        assert "grid.size = 'big'" in message
        assert "NV_MASER__GRID__SIZE" in message

    def test_malformed_name_is_rejected(self):
        with pytest.raises(ConfigError, match="NV_MASER__TRAINING__"):
            env_overrides({"NV_MASER__TRAINING__": "3"})


# ── Merging and dumping ────────────────────────────────────────────────────


class TestMergeAndDump:
    def test_merge_leaves_the_base_untouched(self):
        base = SimConfig()
        merged = merge_config(base, {"training": {"epochs": 3}})
        assert merged.training.epochs == 3
        assert base.training.epochs == SimConfig().training.epochs

    def test_merge_of_nothing_is_a_copy(self):
        base = SimConfig()
        assert merge_config(base, None) == base
        assert merge_config(base, {}) == base

    def test_merge_keeps_values_already_changed_on_the_base(self):
        base = merge_config(SimConfig(), {"training": {"epochs": 3}})
        merged = merge_config(base, {"training": {"batch_size": 8}})
        assert merged.training.epochs == 3
        assert merged.training.batch_size == 8

    def test_dump_round_trips(self, tmp_path):
        config = merge_config(
            SimConfig(),
            {"model": {"architecture": "lstm"}, "viz": {"field_range_tesla": [0.04, 0.06]}},
        )
        path = _write(tmp_path / "dump.yaml", dump_config_yaml(config))
        assert load_config(path, environ={}).config == config

    def test_config_command_prints_a_loadable_effective_config(self, tmp_path, capsys):
        source = _write(tmp_path / "c.yaml", "training:\n  epochs: 7\n")
        main(["--config", source, "--device", "cpu", "config"])
        printed = capsys.readouterr().out
        assert "training.epochs" in printed and "c.yaml" in printed
        assert "device" in printed and "--device" in printed
        path = _write(tmp_path / "printed.yaml", printed)
        effective = load_config(path, environ={}).config
        assert effective.training.epochs == 7
        assert effective.device == "cpu"
