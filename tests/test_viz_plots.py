"""Static plot helpers save a file and report it on any console."""
from __future__ import annotations

import contextlib
import io

import matplotlib

matplotlib.use("Agg", force=True)  # headless: no display, no Tk

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from nv_maser.config import SimConfig  # noqa: E402
from nv_maser.physics.environment import FieldEnvironment  # noqa: E402
from nv_maser.viz import plots  # noqa: E402


@pytest.fixture(scope="module")
def env() -> FieldEnvironment:
    config = SimConfig()
    config.disturbance.seed = 7
    return FieldEnvironment(config)


def _ascii_console() -> io.TextIOWrapper:
    """A console that accepts only ASCII, like a redirected Windows pipe at worst."""
    return io.TextIOWrapper(io.BytesIO(), encoding="ascii", errors="strict")


def _calls(env: FieldEnvironment):
    disturbance = env.disturbance_gen.generate()
    distorted = env.base_field + disturbance
    correction = env.coils.compute_field(np.zeros(env.coils.num_coils))
    return {
        "history": lambda path: plots.plot_training_history(
            {"train_loss": [2.0, 1.0], "val_loss": [2.5, 1.5]}, save_path=path
        ),
        "snapshot": lambda path: plots.plot_field_snapshot(
            distorted, correction, distorted + correction, env.grid, env.coils, save_path=path
        ),
        "coils": lambda path: plots.plot_coil_influence(env.coils, save_path=path),
        "spectrum": lambda path: plots.plot_disturbance_spectrum(disturbance, save_path=path),
    }


@pytest.mark.parametrize("name", ["history", "snapshot", "coils", "spectrum"])
def test_plot_is_saved_and_reported_in_ascii(name, env, tmp_path):
    """The "saved" line held an arrow that such a console cannot encode.

    The plot was written and then the command died with UnicodeEncodeError.
    """
    target = tmp_path / f"{name}.png"
    console = _ascii_console()
    # Redirected here, in the test body: pytest re-installs its own capture
    # stream when the call phase starts, which undoes a fixture's patch.
    with contextlib.redirect_stdout(console):
        figure = _calls(env)[name](str(target))
    plt.close(figure)
    assert target.stat().st_size > 0
    console.flush()
    assert str(target) in console.buffer.getvalue().decode("ascii")


def test_plot_without_a_path_writes_nothing(env, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    figure = plots.plot_coil_influence(env.coils)
    plt.close(figure)
    assert list(tmp_path.iterdir()) == []
    assert capsys.readouterr().out == ""
