"""API tests that start a server of their own.

Which controller is served and with which weights, hot reload, and the
`serve` command. Each test starts its server in
a temporary working directory (see tests/_api_helpers.py); only one server is
alive at a time.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from starlette.testclient import TestClient

from nv_maser.api import server
from nv_maser.api.server import app
from nv_maser.config import ModelArchitecture, SimConfig
from nv_maser.model.controller import build_controller

from ._api_helpers import (
    make_field,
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
            r = c.post("/shim", json=make_field())
            assert r.status_code == 503
            assert "NV_MASER_ALLOW_UNTRAINED" in r.json()["detail"]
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
        train_checkpoint(
            tmp_path,
            model__cnn_channels=[4, 8],
            model__activation="gelu",
            coils__max_current_amps=2.0,
        )
        with serving(tmp_path) as c:
            assert c.get("/health").json()["checkpoint_loaded"] is True
            assert c.post("/shim", json=make_field()).status_code == 200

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
