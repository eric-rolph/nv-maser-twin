"""Tests for neural network controllers."""
import pytest
import torch
from pydantic import ValidationError

from nv_maser.config import CoilConfig, ModelArchitecture, ModelConfig
from nv_maser.model.controller import CNNController, LSTMController, MLPController, build_controller


@pytest.fixture
def cnn_model() -> CNNController:
    return CNNController(64, ModelConfig(architecture=ModelArchitecture.CNN), CoilConfig())


@pytest.fixture
def mlp_model() -> MLPController:
    return MLPController(64, ModelConfig(architecture=ModelArchitecture.MLP), CoilConfig())


def _dummy_input(batch: int = 4) -> torch.Tensor:
    return torch.randn(batch, 1, 64, 64)


def test_cnn_output_shape(cnn_model: CNNController) -> None:
    """CNN: (B, 1, 64, 64) → (B, 8)."""
    x = _dummy_input()
    out = cnn_model(x)
    assert out.shape == (4, 8)


def test_mlp_output_shape(mlp_model: MLPController) -> None:
    """MLP: (B, 1, 64, 64) → (B, 8)."""
    x = _dummy_input()
    out = mlp_model(x)
    assert out.shape == (4, 8)


def test_cnn_output_range(cnn_model: CNNController) -> None:
    """CNN outputs within [-max_current, +max_current]."""
    max_c = CoilConfig().max_current_amps
    out = cnn_model(_dummy_input(16))
    assert float(out.abs().max().item()) <= max_c + 1e-5


def test_mlp_output_range(mlp_model: MLPController) -> None:
    """MLP outputs within [-max_current, +max_current]."""
    max_c = CoilConfig().max_current_amps
    out = mlp_model(_dummy_input(16))
    assert float(out.abs().max().item()) <= max_c + 1e-5


def test_factory_builds_cnn() -> None:
    """build_controller returns CNN."""
    cfg = ModelConfig(architecture=ModelArchitecture.CNN)
    model = build_controller(64, cfg, CoilConfig())
    assert isinstance(model, CNNController)


def test_factory_builds_mlp() -> None:
    """build_controller returns MLP."""
    cfg = ModelConfig(architecture=ModelArchitecture.MLP)
    model = build_controller(64, cfg, CoilConfig())
    assert isinstance(model, MLPController)


def test_unknown_arch_cannot_be_assigned() -> None:
    """An unknown architecture is rejected when it is set, not when it is used."""
    cfg = ModelConfig()
    with pytest.raises(ValidationError):
        cfg.architecture = "unknown"
    assert cfg.architecture is ModelArchitecture.CNN


def test_factory_unknown_arch() -> None:
    """build_controller names the unknown architecture.

    This test used to accept AttributeError, which is how it passed on the
    `'str' object has no attribute 'value'` crash behind every `--arch` run.
    A config that skipped validation must get a ValueError that says so.
    """
    cfg = ModelConfig().model_copy(update={"architecture": "unknown"})
    with pytest.raises(ValueError, match="unknown"):
        build_controller(64, cfg, CoilConfig())


@pytest.mark.parametrize(
    ("arch", "expected"),
    [("cnn", CNNController), ("mlp", MLPController), ("lstm", LSTMController)],
)
def test_factory_accepts_architecture_as_plain_string(arch, expected) -> None:
    """model_copy(update=...) and model_construct() do not validate.

    A plain string that names a real architecture must build that controller
    instead of crashing on `.value`.
    """
    cfg = ModelConfig().model_copy(update={"architecture": arch})
    assert isinstance(cfg.architecture, str)
    assert isinstance(build_controller(64, cfg, CoilConfig()), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_cuda_transfer() -> None:
    """Model transfers to CUDA cleanly."""
    model = build_controller(64, ModelConfig(), CoilConfig()).to("cuda")
    x = _dummy_input().to("cuda")
    out = model(x)
    assert out.device.type == "cuda"
    assert out.shape == (4, 8)


# ---------------------------------------------------------------------------
# LSTM tests
# ---------------------------------------------------------------------------


@pytest.fixture
def lstm_model() -> LSTMController:
    return LSTMController(64, ModelConfig(architecture=ModelArchitecture.LSTM), CoilConfig())


def test_lstm_output_shape(lstm_model: LSTMController) -> None:
    """LSTM: (B, 1, 64, 64) → (B, 8)."""
    out = lstm_model(_dummy_input())
    assert out.shape == (4, 8)


def test_lstm_output_range(lstm_model: LSTMController) -> None:
    """LSTM outputs within [-max_current, +max_current]."""
    max_c = CoilConfig().max_current_amps
    out = lstm_model(_dummy_input(16))
    assert float(out.abs().max().item()) <= max_c + 1e-5


def test_factory_builds_lstm() -> None:
    """build_controller returns LSTMController."""
    cfg = ModelConfig(architecture=ModelArchitecture.LSTM)
    model = build_controller(64, cfg, CoilConfig())
    assert isinstance(model, LSTMController)


def test_backward_pass(cnn_model: CNNController) -> None:
    """Backward pass reaches every parameter with a finite gradient."""
    x = _dummy_input()
    out = cnn_model(x)
    loss = out.sum()
    loss.backward()
    parameters = list(cnn_model.parameters())
    assert parameters, "the controller has no parameters"
    for parameter in parameters:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert any(parameter.grad.abs().sum() > 0 for parameter in parameters)
