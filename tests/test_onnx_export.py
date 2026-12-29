"""Tests for ONNX export of shimming controllers."""
from __future__ import annotations

import pytest

# torch.onnx.export needs the optional onnxscript package ([onnx] extra);
# skip the whole module when it is not installed.
pytest.importorskip("onnxscript")

from nv_maser.config import ModelArchitecture, ModelConfig, SimConfig  # noqa: E402
from nv_maser.export import OnnxExportResult, export_model  # noqa: E402


@pytest.fixture
def default_config() -> SimConfig:
    """Default SimConfig (CNN, 64×64 grid, 8 coils)."""
    return SimConfig()


# ---------------------------------------------------------------------------
# Test 1: export creates the .onnx file on disk
# ---------------------------------------------------------------------------
def test_export_creates_file(tmp_path, default_config):
    out = tmp_path / "model.onnx"
    result = export_model(default_config, output_path=out, checkpoint_path=None)
    assert out.exists(), "export_model must create the .onnx file"
    assert out.stat().st_size > 0, ".onnx file must be non-empty"
    assert result.path == out


# ---------------------------------------------------------------------------
# Test 2: result dataclass fields are correct for default config
# ---------------------------------------------------------------------------
def test_export_returns_result(tmp_path, default_config):
    result = export_model(
        default_config, output_path=tmp_path / "model.onnx", checkpoint_path=None
    )
    assert isinstance(result, OnnxExportResult)
    assert result.arch == "cnn"
    assert result.grid_size == default_config.grid.size
    assert result.num_coils == default_config.coils.num_coils
    assert result.opset == 17


# ---------------------------------------------------------------------------
# Test 3: input / output shapes are correct
# ---------------------------------------------------------------------------
def test_export_input_output_shapes(tmp_path, default_config):
    grid = default_config.grid.size
    num_coils = default_config.coils.num_coils
    result = export_model(
        default_config, output_path=tmp_path / "model.onnx", checkpoint_path=None
    )
    assert result.input_shape == (1, 1, grid, grid)
    assert result.output_shape == (1, num_coils)


# ---------------------------------------------------------------------------
# Test 4: MLP architecture — export succeeds, arch field is correct
# ---------------------------------------------------------------------------
def test_export_mlp_arch(tmp_path):
    config = SimConfig()
    config.model = ModelConfig(architecture=ModelArchitecture.MLP)
    out = tmp_path / "mlp_model.onnx"
    result = export_model(config, output_path=out, checkpoint_path=None)
    assert out.exists()
    assert result.arch == "mlp"
    assert result.output_shape == (1, config.coils.num_coils)


# ---------------------------------------------------------------------------
# Test 5: onnxruntime inference (skipped if onnxruntime is not installed)
# ---------------------------------------------------------------------------
def test_onnx_runtime_inference(tmp_path, default_config):
    ort = pytest.importorskip("onnxruntime")
    import numpy as np

    out = tmp_path / "rt_model.onnx"
    export_model(default_config, output_path=out, checkpoint_path=None)

    sess = ort.InferenceSession(str(out))
    dummy = np.random.randn(1, 1, 64, 64).astype(np.float32)
    outputs = sess.run(None, {"distorted_field": dummy})

    assert len(outputs) == 1, "Expected exactly one output tensor"
    assert tuple(outputs[0].shape) == (1, default_config.coils.num_coils), (
        f"Expected output shape (1, {default_config.coils.num_coils}), "
        f"got {tuple(outputs[0].shape)}"
    )


# ---------------------------------------------------------------------------
# Test 6: all three architectures run in onnxruntime at more than one batch size
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch", list(ModelArchitecture))
def test_exported_model_matches_torch_at_batch_1_and_4(tmp_path, arch):
    ort = pytest.importorskip("onnxruntime")
    import numpy as np
    import torch

    from nv_maser.model.controller import build_controller

    config = SimConfig()
    config.model.architecture = arch
    torch.manual_seed(0)
    model = build_controller(config.grid.size, config.model, config.coils)
    checkpoint = tmp_path / "weights.pt"
    torch.save(model.state_dict(), checkpoint)
    out = tmp_path / f"{arch.value}.onnx"
    result = export_model(config, output_path=out, checkpoint_path=checkpoint)
    assert result.arch == arch.value

    model.eval()
    session = ort.InferenceSession(str(out))
    for batch in (1, 4):
        x = torch.randn(batch, 1, config.grid.size, config.grid.size)
        with torch.no_grad():
            expected = model(x).numpy()
        (got,) = session.run(None, {"distorted_field": x.numpy()})
        assert got.shape == (batch, config.coils.num_coils)
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# Test 7: the export does not depend on a keyword that old torch lacks
# ---------------------------------------------------------------------------
def test_export_works_when_torch_has_no_dynamo_switch(tmp_path, default_config, monkeypatch):
    """`torch.onnx.export(dynamo=...)` exists from torch 2.5; pyproject allows 2.x.

    Passing it unconditionally is a TypeError on the older releases the
    package says it supports.
    """
    import torch

    real_export = torch.onnx.export
    seen: dict = {}

    def export_like_torch_2_4(model, args, f, *, input_names, output_names,
                              dynamic_axes, opset_version, do_constant_folding):
        seen["opset"] = opset_version
        return real_export(
            model, args, f, input_names=input_names, output_names=output_names,
            dynamic_axes=dynamic_axes, opset_version=opset_version,
            do_constant_folding=do_constant_folding, dynamo=False,
        )

    monkeypatch.setattr(torch.onnx, "export", export_like_torch_2_4)
    out = tmp_path / "old_torch.onnx"
    export_model(default_config, output_path=out, checkpoint_path=None)
    assert seen == {"opset": 17}
    assert out.stat().st_size > 0
