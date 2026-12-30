"""API tests that start a server of their own.

Which controller is served and with which weights, hot reload, the `serve`
command, and the reported improvement factor. Each test starts its server in
a temporary working directory (see tests/_api_helpers.py); only one server is
alive at a time.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from starlette.testclient import TestClient

from nv_maser.api import server
from nv_maser.api.server import app
from nv_maser.config import ModelArchitecture, SimConfig
from nv_maser.model.controller import build_controller
from nv_maser.physics.environment import FieldEnvironment

from ._api_helpers import (
    B0,
    GRID,
    NUM_COILS,
    make_field,
    payload,
    refill_rate_limit_bucket,
    serving,
    sha256,
    train_checkpoint,
)


@pytest.fixture(autouse=True)
def _full_rate_limit_bucket():
    refill_rate_limit_bucket()


@pytest.fixture(scope="module")
def workdir(tmp_path_factory) -> Path:
    """A directory holding a trained default checkpoint."""
    directory = tmp_path_factory.mktemp("served")
    train_checkpoint(directory)
    return directory


def constant_output_state(
    state: dict[str, torch.Tensor], pre_tanh: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Weights with which a controller returns the same currents for any field.

    Everything is zero except the batch-norm statistics, which are kept so
    that the normalisation stays finite, and the bias of the last layer,
    which becomes *pre_tanh*: the output is tanh(pre_tanh) * max_current.
    """
    constant = {
        name: value.clone()
        if name.endswith(("running_var", "num_batches_tracked"))
        else torch.zeros_like(value)
        for name, value in state.items()
    }
    last_bias = [name for name in constant if name.endswith(".bias")][-1]
    constant[last_bias] = pre_tanh.to(constant[last_bias].dtype)
    return constant


def shim_errors(client: TestClient) -> int:
    """The value of nv_maser_shim_errors_total."""
    text = client.get("/metrics").text
    return int(re.search(r"^nv_maser_shim_errors_total (\d+)$", text, re.M).group(1))


# ---------------------------------------------------------------------------
# improvement_factor
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def constant_controller_dir(tmp_path_factory) -> tuple[Path, np.ndarray]:
    """A checkpoint whose controller always returns the same currents.

    All weights are zero and the bias of the last layer is atanh(currents),
    so the correction is known exactly and a field can be built that it
    cancels to any chosen degree. Returns the directory and that correction.
    """
    directory = tmp_path_factory.mktemp("constant")
    path = train_checkpoint(directory)
    config = SimConfig()
    env = FieldEnvironment(config)
    mask = env.grid.active_zone_mask

    currents = np.zeros(NUM_COILS)
    currents[:2] = (1.0e-3, -0.6e-3)
    pattern = np.asarray(env.coils.compute_field(currents), dtype=np.float64)
    # The coil model is linear in the currents: scale them so that the
    # correction has a standard deviation of 4.9 µT in the active zone.
    currents *= 4.9e-6 / pattern[mask].std()

    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_controller(config.grid.size, config.model, config.coils)
    state = constant_output_state(
        model.state_dict(),
        torch.atanh(
            torch.tensor(currents / config.coils.max_current_amps, dtype=torch.float64)
        ),
    )
    saved["model_state"] = state
    torch.save(saved, path)

    # What the float32 controller really returns, to full precision.
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        served = model(torch.zeros(1, 1, GRID, GRID)).squeeze(0).numpy()
    return directory, np.asarray(env.coils.compute_field(served), dtype=np.float64)


@pytest.fixture
def constant_controller(constant_controller_dir):
    directory, pattern = constant_controller_dir
    with serving(directory) as c:
        yield c, pattern


def test_improvement_factor_is_not_capped_below_one_microtesla(constant_controller):
    """5 µT corrected to 0.1 µT is a variance ratio of 2,500, not 25.

    The corrected variance used to be floored at 1e-12 T², which is (1 µT)².
    Every correction that ends below 1 µT was therefore under-reported, here
    by a factor of 100.
    """
    c, pattern = constant_controller
    # The controller adds `pattern`; this field leaves 2 % of it uncorrected.
    field = B0 - pattern / 0.98
    r = c.post("/shim", json=payload(field))
    assert r.status_code == 200, r.text
    body = r.json()
    assert np.sqrt(body["distorted_field_variance"]) == pytest.approx(5.0e-6, rel=1e-3)
    assert np.sqrt(body["corrected_field_variance"]) == pytest.approx(0.1e-6, rel=1e-2)
    assert body["improvement_factor"] == pytest.approx(2500.0, rel=2e-2)


def test_improvement_factor_is_null_below_float32_resolution(constant_controller):
    """An exact cancellation has no measurable ratio; it reported 24x."""
    c, pattern = constant_controller
    r = c.post("/shim", json=payload(B0 - pattern))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["corrected_field_variance"] < (B0 * np.finfo(np.float32).eps) ** 2
    assert body["improvement_factor"] is None


# ---------------------------------------------------------------------------
# Startup: which controller is served, and with which weights
# ---------------------------------------------------------------------------

LSTM_16 = {
    "model__architecture": ModelArchitecture.LSTM,
    "coils__num_coils": 16,
    "grid__size": 32,
}


@pytest.fixture(scope="module")
def lstm_workdir(tmp_path_factory) -> Path:
    """The README's "Change the settings" example: LSTM, 16 coils (here on a 32 grid)."""
    directory = tmp_path_factory.mktemp("lstm")
    train_checkpoint(directory, **LSTM_16)
    return directory


class TestStartup:
    def test_a_non_default_checkpoint_is_served(self, lstm_workdir):
        """Startup failed: 'Error(s) in loading state_dict for CNNController'.

        The server built the default CNN whatever had been trained, so only a
        default checkpoint could ever be served.
        """
        with serving(lstm_workdir) as c:
            health = c.get("/health").json()
            assert (health["arch"], health["coils"], health["grid_size"]) == ("lstm", 16, 32)
            assert health["checkpoint_loaded"] is True
            r = c.post("/shim", json=make_field(rows=32, cols=32))
            assert r.status_code == 200, r.text
            assert len(r.json()["currents"]) == 16
            assert c.get("/info").json()["num_coils"] == 16
            assert 'nv_maser_arch{arch="lstm"} 1' in c.get("/metrics").text

    def test_without_a_checkpoint_shim_refuses(self, tmp_path):
        """It reported model_loaded: true and answered from random weights."""
        with serving(tmp_path) as c:
            health = c.get("/health").json()
            assert health["model_loaded"] is False
            assert health["status"] == "no_checkpoint"
            assert health["checkpoint_loaded"] is False
            assert health["checkpoint_sha256"] is None
            errors_before = shim_errors(c)
            r = c.post("/shim", json=make_field())
            assert r.status_code == 503
            assert "NV_MASER_ALLOW_UNTRAINED" in r.json()["detail"]
            assert shim_errors(c) == errors_before + 1  # a refusal is an error
            assert "nv_maser_checkpoint_loaded 0" in c.get("/metrics").text.splitlines()

    @pytest.mark.parametrize("value", ["1", "true", "YES"])
    def test_untrained_serving_is_an_explicit_choice(self, tmp_path, value):
        with serving(tmp_path, NV_MASER_ALLOW_UNTRAINED=value) as c:
            health = c.get("/health").json()
            assert health["status"] == "untrained"
            assert health["model_loaded"] is True
            assert health["checkpoint_loaded"] is False
            assert c.post("/shim", json=make_field()).status_code == 200

    @pytest.mark.parametrize("value", ["0", "false", ""])
    def test_untrained_serving_can_be_switched_off_explicitly(self, tmp_path, value):
        with serving(tmp_path, NV_MASER_ALLOW_UNTRAINED=value) as c:
            assert c.post("/shim", json=make_field()).status_code == 503

    def test_unreadable_allow_untrained_value_stops_startup(self, tmp_path):
        with pytest.raises(ValueError, match="NV_MASER_ALLOW_UNTRAINED"):
            with serving(tmp_path, NV_MASER_ALLOW_UNTRAINED="maybe"):
                pass

    def test_checkpoint_variable_selects_the_file(self, tmp_path, lstm_workdir):
        checkpoint = lstm_workdir / "checkpoints" / "best.pt"
        with serving(tmp_path, NV_MASER_CHECKPOINT=str(checkpoint)) as c:
            health = c.get("/health").json()
            assert health["arch"] == "lstm"
            assert health["checkpoint_sha256"] == sha256(checkpoint)

    def test_a_named_checkpoint_must_exist(self, tmp_path):
        with pytest.raises(RuntimeError, match="checkpoint not found"):
            with serving(tmp_path, NV_MASER_CHECKPOINT=str(tmp_path / "missing.pt")):
                pass

    def test_config_variable_applies_to_the_server(self, tmp_path):
        """The server ignored every configuration source."""
        config = tmp_path / "server.yaml"
        config.write_text(
            "grid:\n  size: 32\ncoils:\n  num_coils: 16\nmodel:\n  architecture: mlp\n"
        )
        with serving(
            tmp_path, NV_MASER_CONFIG=str(config), NV_MASER_ALLOW_UNTRAINED="1"
        ) as c:
            health = c.get("/health").json()
            assert (health["arch"], health["coils"], health["grid_size"]) == ("mlp", 16, 32)

    def test_environment_overrides_apply_to_the_server(self, tmp_path):
        with serving(
            tmp_path, NV_MASER__MODEL__ARCHITECTURE="mlp", NV_MASER_ALLOW_UNTRAINED="1"
        ) as c:
            assert c.get("/health").json()["arch"] == "mlp"

    def test_a_setting_that_contradicts_the_checkpoint_stops_startup(
        self, tmp_path, lstm_workdir
    ):
        """An 8-coil rig must not be handed a 16-coil controller, or vice versa."""
        config = tmp_path / "rig.yaml"
        config.write_text("coils:\n  num_coils: 8\n")
        checkpoint = lstm_workdir / "checkpoints" / "best.pt"
        with pytest.raises(RuntimeError) as excinfo:
            with serving(
                tmp_path, NV_MASER_CONFIG=str(config), NV_MASER_CHECKPOINT=str(checkpoint)
            ):
                pass
        message = str(excinfo.value)
        assert "coils.num_coils" in message
        assert "8" in message and "16" in message

    def test_a_setting_that_agrees_with_the_checkpoint_is_fine(self, tmp_path, lstm_workdir):
        config = tmp_path / "rig.yaml"
        config.write_text("coils:\n  num_coils: 16\nmodel:\n  architecture: lstm\n")
        checkpoint = lstm_workdir / "checkpoints" / "best.pt"
        with serving(
            tmp_path, NV_MASER_CONFIG=str(config), NV_MASER_CHECKPOINT=str(checkpoint)
        ) as c:
            assert c.get("/health").json()["checkpoint_loaded"] is True

    def test_checkpoint_carries_everything_needed_to_rebuild_it(self, tmp_path):
        """Layer sizes, activation and current limit are not in arch/grid/coils."""
        path = train_checkpoint(
            tmp_path,
            model__cnn_channels=[4, 8],
            model__activation="gelu",
            coils__max_current_amps=2.0,
        )
        meta = torch.load(path, map_location="cpu", weights_only=True)["meta"]
        assert meta["model"]["cnn_channels"] == [4, 8]
        assert meta["model"]["activation"] == "gelu"
        assert meta["max_current_amps"] == 2.0
        with serving(tmp_path) as c:
            assert c.get("/health").json()["checkpoint_loaded"] is True
            assert c.post("/shim", json=make_field()).status_code == 200

    def test_served_controller_keeps_the_current_limit_it_was_trained_with(self, tmp_path):
        """The limit scales the network output; it is not one of the weights.

        A controller trained for 2 A and served with the default limit of 1 A
        returns half of every current it was trained to command, with HTTP
        200. The checkpoint records the limit and the server applies it: a
        saturated controller must reach the 2 A it was trained with.
        """
        assert SimConfig().coils.max_current_amps != 2.0  # else the test proves nothing
        path = train_checkpoint(tmp_path, coils__max_current_amps=2.0)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        saved["model_state"] = constant_output_state(
            saved["model_state"], torch.full((NUM_COILS,), 20.0)  # tanh(20) == 1
        )
        torch.save(saved, path)
        with serving(tmp_path) as c:
            r = c.post("/shim", json=make_field())
            assert r.status_code == 200, r.text
            assert r.json()["currents"] == pytest.approx([2.0] * NUM_COILS)

    def test_field_tolerance_variable_narrows_the_accepted_range(self, workdir):
        field = np.full((GRID, GRID), B0 * 1.05)
        with serving(workdir) as c:
            assert c.post("/shim", json=payload(field)).status_code == 200
        with serving(workdir, NV_MASER_FIELD_TOLERANCE="0.01") as c:
            r = c.post("/shim", json=payload(field))
            assert r.status_code == 422
            assert f"{0.01 * B0 * 1e3:.4g} mT of B0" in r.json()["detail"]

    @pytest.mark.parametrize("value", ["wide", "0", "-0.2", "nan"])
    def test_unreadable_field_tolerance_stops_startup(self, workdir, value):
        with pytest.raises(ValueError, match="NV_MASER_FIELD_TOLERANCE"):
            with serving(workdir, NV_MASER_FIELD_TOLERANCE=value):
                pass


class TestLegacyCheckpoints:
    """Checkpoints without the recorded settings (older runs, bare state dicts)."""

    @staticmethod
    def _bare_state_dict(directory: Path, **overrides) -> Path:
        config = SimConfig()
        for dotted, value in overrides.items():
            section, key = dotted.split("__")
            setattr(getattr(config, section), key, value)
        model = build_controller(config.grid.size, config.model, config.coils)
        path = directory / "checkpoints" / "best.pt"
        path.parent.mkdir(parents=True)
        torch.save(model.state_dict(), path)
        return path

    def test_bare_default_state_dict_is_served(self, tmp_path):
        self._bare_state_dict(tmp_path)
        with serving(tmp_path) as c:
            assert c.get("/health").json()["checkpoint_loaded"] is True

    def test_bare_non_default_state_dict_asks_for_its_config(self, tmp_path):
        self._bare_state_dict(tmp_path, model__architecture=ModelArchitecture.MLP)
        with pytest.raises(RuntimeError, match="NV_MASER_CONFIG"):
            with serving(tmp_path):
                pass

    def test_bare_non_default_state_dict_loads_with_its_config(self, tmp_path):
        self._bare_state_dict(tmp_path, model__architecture=ModelArchitecture.MLP)
        config = tmp_path / "mlp.yaml"
        config.write_text("model:\n  architecture: mlp\n")
        with serving(tmp_path, NV_MASER_CONFIG=str(config)) as c:
            health = c.get("/health").json()
            assert (health["arch"], health["checkpoint_loaded"]) == ("mlp", True)

    def test_file_that_is_not_a_checkpoint_stops_startup(self, tmp_path):
        path = tmp_path / "checkpoints" / "best.pt"
        path.parent.mkdir()
        path.write_bytes(b"not a checkpoint")
        with pytest.raises(RuntimeError, match="not a loadable checkpoint"):
            with serving(tmp_path):
                pass

    @staticmethod
    def _older_trainer_checkpoint(directory: Path, **overrides) -> Path:
        """What the Trainer wrote before it recorded the model settings.

        Its ``meta`` named the architecture, the grid size and the coil count
        only: no ``model`` and no ``max_current_amps``.
        """
        path = train_checkpoint(directory, **overrides)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        del saved["meta"]["model"], saved["meta"]["max_current_amps"]
        assert {"arch", "grid_size", "num_coils"} <= set(saved["meta"])
        torch.save(saved, path)
        return path

    def test_older_trainer_checkpoint_is_served_as_what_it_names(self, tmp_path):
        """Architecture, grid and coil count come from the older record too."""
        self._older_trainer_checkpoint(tmp_path, **LSTM_16)
        with serving(tmp_path) as c:
            health = c.get("/health").json()
            assert (health["arch"], health["coils"], health["grid_size"]) == ("lstm", 16, 32)
            assert health["checkpoint_loaded"] is True
            r = c.post("/shim", json=make_field(rows=32, cols=32))
            assert r.status_code == 200, r.text
            assert len(r.json()["currents"]) == 16

    def test_older_trainer_checkpoint_conflicts_with_another_architecture(self, tmp_path):
        self._older_trainer_checkpoint(tmp_path, **LSTM_16)
        config = tmp_path / "mlp.yaml"
        config.write_text("model:\n  architecture: mlp\n")
        with pytest.raises(RuntimeError) as excinfo:
            with serving(tmp_path, NV_MASER_CONFIG=str(config)):
                pass
        message = str(excinfo.value)
        assert "model.architecture" in message
        assert "'mlp'" in message and "'lstm'" in message


# ---------------------------------------------------------------------------
# A checkpoint file is data, never code
# ---------------------------------------------------------------------------

_code_run_by_unpickling: list[str] = []


def _note_code_execution(tag: str) -> dict:
    _code_run_by_unpickling.append(tag)
    return {}


class _RunsCodeWhenUnpickled:
    """Stands for any object that makes ``pickle`` call a function on load."""

    def __reduce__(self):
        return (_note_code_execution, ("ran",))


class TestCheckpointFilesAreNotTrusted:
    """``/reload`` reads the checkpoint file again whenever it is asked to.

    Whoever can write that file must not thereby be able to run code in the
    server, so it is loaded as tensors and plain containers only.
    """

    @staticmethod
    def _add_code(path: Path) -> None:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        saved["meta"]["note"] = _RunsCodeWhenUnpickled()
        torch.save(saved, path)
        _code_run_by_unpickling.clear()

    def test_startup_refuses_a_checkpoint_that_carries_code(self, tmp_path):
        self._add_code(train_checkpoint(tmp_path))
        with pytest.raises(RuntimeError, match="not a loadable checkpoint"):
            with serving(tmp_path):
                pass
        assert _code_run_by_unpickling == []

    def test_reload_refuses_a_checkpoint_that_carries_code(self, tmp_path):
        path = train_checkpoint(tmp_path)
        with serving(tmp_path) as c:
            before = c.get("/health").json()
            self._add_code(path)
            r = c.post("/reload")
            assert r.status_code == 409
            assert "not a loadable checkpoint" in r.json()["detail"]
            assert _code_run_by_unpickling == []
            after = c.get("/health").json()
            assert after["checkpoint_sha256"] == before["checkpoint_sha256"]
            assert c.post("/shim", json=make_field()).status_code == 200


# ---------------------------------------------------------------------------
# /reload tests
# ---------------------------------------------------------------------------

class TestReload:
    def test_reload_no_checkpoint(self, tmp_path):
        """POST /reload returns 404 when there is no checkpoint file."""
        with serving(tmp_path) as c:
            r = c.post("/reload")
            assert r.status_code == 404
            assert "best.pt" in r.json()["detail"]

    def test_reload_loads_a_checkpoint_that_appeared_after_startup(self, tmp_path):
        """Start empty, train, reload: the way to bring a new server up."""
        with serving(tmp_path) as c:
            assert c.post("/shim", json=make_field()).status_code == 503
            path = train_checkpoint(tmp_path)
            r = c.post("/reload")
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["status"] == "reloaded"
            assert body["arch"] == "cnn"
            assert body["checkpoint_sha256"] == sha256(path)
            assert c.get("/health").json()["status"] == "ok"
            assert c.post("/shim", json=make_field()).status_code == 200

    def test_reload_switches_to_a_different_architecture(self, tmp_path):
        """A reload that changes the network also changes grid and coil count."""
        train_checkpoint(tmp_path)
        with serving(tmp_path) as c:
            before = c.get("/health").json()
            train_checkpoint(tmp_path, **LSTM_16)
            assert c.post("/reload").status_code == 200
            after = c.get("/health").json()
            assert (before["arch"], after["arch"]) == ("cnn", "lstm")
            assert (after["coils"], after["grid_size"]) == (16, 32)
            assert after["checkpoint_sha256"] != before["checkpoint_sha256"]
            r = c.post("/shim", json=make_field(rows=32, cols=32))
            assert r.status_code == 200 and len(r.json()["currents"]) == 16

    def test_reload_of_a_broken_file_keeps_the_running_model(self, tmp_path):
        path = train_checkpoint(tmp_path)
        with serving(tmp_path) as c:
            before = c.get("/health").json()
            path.write_bytes(b"truncated upload")
            r = c.post("/reload")
            assert r.status_code == 409
            assert "not a loadable checkpoint" in r.json()["detail"]
            after = c.get("/health").json()
            for key in ("status", "arch", "checkpoint_loaded", "checkpoint_sha256"):
                assert after[key] == before[key]
            assert c.post("/shim", json=make_field()).status_code == 200


# ---------------------------------------------------------------------------
# `python -m nv_maser serve`
# ---------------------------------------------------------------------------

class TestServeCommand:
    """`serve` passed nothing on: --config and --arch had no effect."""

    @staticmethod
    def _serve(directory: Path, *argv: str, **env: str) -> dict:
        """Run the serve command with uvicorn replaced by an in-process client."""
        import sys
        from unittest.mock import patch

        from nv_maser.main import main

        seen: dict = {}

        def fake_uvicorn_run(app_path, **kwargs):
            assert app_path == "nv_maser.api.server:app"
            seen.update(kwargs)
            with TestClient(app) as c:
                seen["health"] = c.get("/health").json()

        with pytest.MonkeyPatch.context() as patcher:
            patcher.chdir(directory)
            for name in list(os.environ):
                if name.upper().startswith("NV_MASER_"):
                    patcher.delenv(name)
            for name, value in env.items():
                patcher.setenv(name, value)
            patcher.setattr(server, "_API_KEY", None)
            with patch.object(sys, "argv", ["nv_maser", *argv]), \
                 patch("uvicorn.run", side_effect=fake_uvicorn_run):
                main()
        return seen

    def test_arch_flag_reaches_the_server(self, tmp_path):
        seen = self._serve(tmp_path, "--arch", "lstm", "serve", NV_MASER_ALLOW_UNTRAINED="1")
        assert seen["health"]["arch"] == "lstm"
        assert (seen["host"], seen["port"]) == ("127.0.0.1", 8000)

    def test_config_file_reaches_the_server(self, tmp_path):
        config = tmp_path / "c.yaml"
        config.write_text("coils:\n  num_coils: 16\n")
        seen = self._serve(
            tmp_path, "--config", str(config), "serve", NV_MASER_ALLOW_UNTRAINED="1"
        )
        assert seen["health"]["coils"] == 16

    def test_allow_untrained_flag(self, tmp_path):
        assert self._serve(tmp_path, "serve")["health"]["status"] == "no_checkpoint"
        seen = self._serve(tmp_path, "serve", "--allow-untrained")
        assert seen["health"]["status"] == "untrained"

    def test_checkpoint_flag_selects_the_file(self, tmp_path, lstm_workdir):
        checkpoint = lstm_workdir / "checkpoints" / "best.pt"
        seen = self._serve(tmp_path, "serve", "--checkpoint", str(checkpoint))
        assert seen["health"]["arch"] == "lstm"
        assert seen["health"]["checkpoint_sha256"] == sha256(checkpoint)

    def test_without_flags_the_default_checkpoint_is_served(self, workdir):
        seen = self._serve(workdir, "serve")
        assert seen["health"]["status"] == "ok"

    def test_missing_checkpoint_is_one_clear_line(self, tmp_path):
        with pytest.raises(SystemExit) as excinfo:
            self._serve(tmp_path, "serve", "--checkpoint", str(tmp_path / "missing.pt"))
        assert "checkpoint not found" in str(excinfo.value)

    def test_flag_that_contradicts_the_checkpoint_is_one_clear_line(
        self, tmp_path, lstm_workdir
    ):
        checkpoint = lstm_workdir / "checkpoints" / "best.pt"
        with pytest.raises(SystemExit) as excinfo:
            self._serve(tmp_path, "--arch", "mlp", "serve", "--checkpoint", str(checkpoint))
        message = str(excinfo.value)
        assert "model.architecture" in message
        assert "'mlp'" in message and "'lstm'" in message

    def test_settings_do_not_leak_into_the_next_server(self, tmp_path):
        self._serve(tmp_path, "--arch", "lstm", "serve", "--allow-untrained")
        with serving(tmp_path, NV_MASER_ALLOW_UNTRAINED="1") as c:
            assert c.get("/health").json()["arch"] == "cnn"
