"""
CLI integration tests for NV Maser Digital Twin.

Run with:
    pytest tests/test_cli.py -v
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent
SCRIPTS = REPO / "scripts"


def _run(*args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    """Run a command in the repo root and return the result."""
    return subprocess.run(
        list(args),
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(REPO),
    )


# ---------------------------------------------------------------------------
# 1. python -m nv_maser --help
# ---------------------------------------------------------------------------
def test_main_help():
    result = _run(sys.executable, "-m", "nv_maser", "--help")
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# 2. python scripts/train_rl.py --help
# ---------------------------------------------------------------------------
def test_train_rl_help():
    result = _run(sys.executable, str(SCRIPTS / "train_rl.py"), "--help")
    assert result.returncode == 0, result.stderr
    # Verify --config flag is advertised
    assert "--config" in result.stdout, (
        "--config flag not found in train_rl.py --help output"
    )


# ---------------------------------------------------------------------------
# 3. python -m nv_maser dataset --help
# ---------------------------------------------------------------------------
def test_dataset_subcommand_help():
    result = _run(sys.executable, "-m", "nv_maser", "dataset", "--help")
    assert result.returncode == 0, result.stderr
    assert "--num-samples" in result.stdout, (
        "--num-samples not found in dataset --help output"
    )


# ---------------------------------------------------------------------------
# 4. Build a tiny dataset (10 samples) and verify cache dir is created
# ---------------------------------------------------------------------------
def test_dataset_build_small(tmp_path):
    cache_dir = tmp_path / "cache"
    result = _run(
        sys.executable, "-m", "nv_maser",
        "dataset",
        "--num-samples", "10",
        "--cache-dir", str(cache_dir),
    )
    assert result.returncode == 0, result.stderr
    assert cache_dir.exists(), "Cache directory was not created"
    # Expect at least one .npz file inside
    npz_files = list(cache_dir.glob("*.npz"))
    assert len(npz_files) >= 1, f"No .npz files found in {cache_dir}"


# ---------------------------------------------------------------------------
# 5. train_rl.py honours --config YAML (2 episodes, 5 steps → quick)
# ---------------------------------------------------------------------------
def test_train_rl_config_flag(tmp_path):
    yaml_path = tmp_path / "override.yaml"
    # Write a minimal YAML override — just override a training field so we
    # verify the flag is parsed without errors; actual training params come
    # from the CLI args below.
    yaml_path.write_text("training:\n  epochs: 1\n")

    result = _run(
        sys.executable,
        str(SCRIPTS / "train_rl.py"),
        "--config", str(yaml_path),
        "--episodes", "2",
        "--steps", "5",
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# 6. Real training runs through `python -m nv_maser`, in a scratch directory
# ---------------------------------------------------------------------------
def _run_cli(cwd: Path, *args: str, timeout: int = 180) -> subprocess.CompletedProcess:
    """Run `python -m nv_maser` in *cwd* with output on a pipe that only takes ASCII.

    A redirected Windows console uses the ANSI code page; forcing ASCII here
    gives every platform that worst case, so the result is the same everywhere.
    """
    import os

    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("NV_MASER_")}
    env["PYTHONIOENCODING"] = "ascii"
    env["MPLBACKEND"] = "Agg"
    return subprocess.run(
        [sys.executable, "-m", "nv_maser", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(cwd),
        env=env,
    )


def test_train_with_arch_flag_saves_that_architecture(tmp_path):
    """The README's `--arch lstm ... train` crashed on a str where an enum belongs."""
    import torch

    result = _run_cli(
        tmp_path, "--device", "cpu", "--arch", "lstm", "--epochs", "1", "--samples", "32", "train"
    )
    assert result.returncode == 0, result.stderr
    saved = torch.load(
        tmp_path / "checkpoints" / "best.pt", map_location="cpu", weights_only=True
    )
    assert saved["meta"]["arch"] == "lstm"


def test_train_with_too_few_samples_is_one_line_not_a_traceback(tmp_path):
    """Five samples with the default validation split leave nothing to validate on.

    The real command ended with `ZeroDivisionError: float division by zero`
    after it had generated the data.
    """
    result = _run_cli(tmp_path, "--device", "cpu", "--epochs", "1", "--samples", "5", "train")
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert "ZeroDivisionError" not in result.stderr
    (line,) = [ln for ln in result.stderr.splitlines() if "training.num_samples" in ln]
    assert "(--samples)" in line and "training.val_split" in line
    assert not (tmp_path / "checkpoints").exists()


def test_train_succeeds_when_the_console_cannot_encode_its_status_lines(tmp_path):
    """Status lines contain an ellipsis and an arrow that a narrow console rejects.

    With output redirected on Windows (cp1252) the arrow printed after the
    plot was saved raised UnicodeEncodeError, so `train` exited with code 1
    although the checkpoint and the plot had been written.
    """
    result = _run_cli(tmp_path, "--device", "cpu", "--epochs", "1", "--samples", "32", "train")
    assert result.returncode == 0, result.stderr
    assert "UnicodeEncodeError" not in result.stderr
    assert (tmp_path / "checkpoints" / "best.pt").exists()
    assert (tmp_path / "training_curves.png").exists()
