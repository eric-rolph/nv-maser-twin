"""Shared helpers for the API tests: real checkpoints and real server startups.

Every server is started the way a real one starts: in a working directory of
its own (under pytest's tmp_path) and with the NV_MASER_* variables set for
that test. Nothing depends on the developer's ./checkpoints or shell.

Only one server can be alive at a time: the app keeps its state in the
module, as a server process does.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from starlette.testclient import TestClient

from nv_maser.api import server
from nv_maser.api.server import app
from nv_maser.config import SimConfig
from nv_maser.model.training import Trainer

B0 = SimConfig().field.b0_tesla
GRID = SimConfig().grid.size
NUM_COILS = SimConfig().coils.num_coils


def make_field(rows: int = GRID, cols: int = GRID, value: float = B0) -> dict:
    """A JSON payload with a rows×cols field, uniform at *value* tesla."""
    return {"distorted_field": np.full((rows, cols), value).tolist()}


def payload(field: np.ndarray) -> dict:
    return {"distorted_field": np.asarray(field, dtype=np.float64).tolist()}


def train_checkpoint(directory: Path, **overrides) -> Path:
    """Write ``directory/checkpoints/best.pt`` with the real Trainer.

    *overrides* are config keys written ``section__key`` (``grid__size=32``).
    """
    config = SimConfig()
    config.device = "cpu"
    config.disturbance.seed = 11
    config.training.epochs = 1
    config.training.num_samples = 20
    config.training.batch_size = 10
    config.training.checkpoint_dir = str(directory / "checkpoints")
    for dotted, value in overrides.items():
        section, key = dotted.split("__")
        setattr(getattr(config, section), key, value)
    torch.manual_seed(0)
    Trainer(config).train()
    return directory / "checkpoints" / "best.pt"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextlib.contextmanager
def serving(
    directory: Path, *, raise_server_exceptions: bool = True, **env: str
) -> Iterator[TestClient]:
    """Start the app as a server process would: cwd=*directory*, *env* set.

    Every other NV_MASER_* variable is removed and authentication is off
    unless a test turns it on.
    """
    with pytest.MonkeyPatch.context() as patcher:
        patcher.chdir(directory)
        for name in list(os.environ):
            if name.upper().startswith("NV_MASER_"):
                patcher.delenv(name)
        for name, value in env.items():
            patcher.setenv(name, value)
        patcher.setattr(server, "_API_KEY", None)
        with TestClient(app, raise_server_exceptions=raise_server_exceptions) as client:
            yield client


def refill_rate_limit_bucket() -> None:
    """No test is throttled by the requests of the tests before it."""
    import time

    with server._rate_limiter._lock:
        server._rate_limiter._tokens = float(server._rate_limiter._max)
        server._rate_limiter._last = time.monotonic()
