"""ONNX FP32 -> INT8 (static PTQ, QDQ) + accuracy after quantization."""
import math

import pandas as pd
import pytest
import torch
import torch.nn as nn

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

import onnx  # noqa: E402
from test_train import fake_eurosat  # noqa: E402

from eo_edge_zoo import quantize  # noqa: E402
from eo_edge_zoo.train import main as train_main  # noqa: E402


def separable(n=200, seed=0):
    """2-class data a small conv net learns perfectly: class = sign of channel-0 mean."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, 8, 8, generator=generator)
    y = (x[:, 0].mean((1, 2)) > 0).long()
    return x, y


def trained_toy_net():
    x, y = separable()
    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(200):
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
    return model.eval()


def test_int8_model_is_quantized_and_keeps_predictions(tmp_path):
    model, (x, y) = trained_toy_net(), separable(seed=1)
    fp32 = quantize.export_fp32(model, x[:1], str(tmp_path / "m_fp32.onnx"))
    int8 = quantize.quantize_int8(fp32, str(tmp_path / "m_int8.onnx"), calib=separable(seed=2)[0][:64].numpy())
    ops = {node.op_type for node in onnx.load(int8).graph.node}
    assert {"QuantizeLinear", "DequantizeLinear"} <= ops  # QDQ format (what TensorRT consumes)
    preds_fp32, preds_int8 = quantize.predict(fp32, x.numpy()), quantize.predict(int8, x.numpy())
    with torch.no_grad():
        assert (preds_fp32 == model(x).argmax(1).numpy()).all()  # ONNX FP32 == torch
    assert (preds_int8 == preds_fp32).mean() >= 0.95
    assert (preds_int8 == y.numpy()).mean() >= 0.9


def test_calibration_draws_seeded_samples_from_train_split_only():
    data = fake_eurosat(n=40)
    data["test"] = (torch.full_like(data["test"][0], -1), data["test"][1])  # would show up if test were used
    idx_a, idx_b = quantize.calib_idx(data, n=16, seed=0), quantize.calib_idx(data, n=16, seed=0)
    assert (idx_a == idx_b).all() and len(set(idx_a.tolist())) == 16 and idx_a.max() < 40
    assert len(quantize.calib_idx(data, n=999, seed=0)) == 40  # capped at train size


@pytest.fixture
def checkpoint_dir(tmp_path):
    """One tiny FT run with saved weights -> out_dir with ckpt/<hash>.pt."""
    data = fake_eurosat()
    row = train_main(["--set", "backbone=resnet50", "init=s2_ssl", "frac=1.0", "epochs=1", "bs=8", "img_size=32",
                      "pretrained=false", "accelerator=cpu", "precision=32-true", "progress=false", "save_ckpt=true",
                      f"out_dir={tmp_path}"], data=data)
    return tmp_path, data, row


def cli(out_dir, data, *extra):
    return quantize.main([str(out_dir / "ckpt"), "--calib-n", "16", "--latency-iters", "2", *extra],
                      data={"eurosat": data})


def test_cli_writes_one_row_per_checkpoint_with_fp32_and_int8_accuracy(checkpoint_dir):
    out_dir, data, row = checkpoint_dir
    cli(out_dir, data)
    df = quantize.read_quant(str(out_dir / "quant.csv"))
    assert list(df.columns) == quantize.QUANT_COLS and len(df) == 1
    saved = df.iloc[0]
    assert (saved.config_hash, saved.backbone, saved.init, saved.seed, saved.status) == (
        row["config_hash"], "resnet50", "s2_ssl", 0, "ok")
    assert saved.top1_test_torch == pytest.approx(row["top1_test"])
    assert saved.top1_test_fp32 == pytest.approx(row["top1_test"], abs=1 / 24)  # ONNX FP32 ≈ torch (≤1 flip)
    assert saved.int8_drop_pp == pytest.approx(100 * (saved.top1_test_fp32 - saved.top1_test_int8))
    assert 0 <= saved.int8_agree <= 1 and saved.int8_MB < saved.fp32_MB and saved.calib_n == 16
    assert saved.ort_fp32_ms > 0 and saved.ort_int8_ms > 0
    for name in ("fp32", "int8_minmax_n16"):
        assert (out_dir / "onnx" / f"{row['config_hash']}_{name}.onnx").is_file()


def test_rerun_skips_done_checkpoints(checkpoint_dir, monkeypatch):
    out_dir, data, _ = checkpoint_dir
    cli(out_dir, data)
    monkeypatch.setattr(quantize, "export_fp32", lambda *a, **k: pytest.fail("done checkpoint re-exported"))
    cli(out_dir, data)
    assert len(pd.read_csv(out_dir / "quant.csv")) == 1
    monkeypatch.undo()
    cli(out_dir, data, "--method", "percentile")  # other calibration = new quantization, kept side by side
    df = quantize.read_quant(str(out_dir / "quant.csv"))
    assert sorted(df.calib_method) == ["minmax", "percentile"] and (df.status == "ok").all()
    assert len(list((out_dir / "onnx").glob("*_int8_*.onnx"))) == 2


def test_export_failure_is_logged_as_row_and_retried_later(checkpoint_dir, monkeypatch):
    out_dir, data, _ = checkpoint_dir

    def boom(*args, **kwargs):
        raise RuntimeError("unsupported op aten::foo")
    monkeypatch.setattr(quantize, "export_fp32", boom)
    cli(out_dir, data)
    failed = pd.read_csv(out_dir / "quant.csv").iloc[0]
    assert failed.status.startswith("export failed") and "aten::foo" in failed.status
    assert math.isnan(failed.top1_test_int8) and failed.top1_test_torch > -1  # torch acc still recorded
    monkeypatch.undo()
    cli(out_dir, data)
    df = pd.read_csv(out_dir / "quant.csv")
    assert df.status.tolist() == [failed.status, "ok"]  # failure retried; history kept
    assert len(quantize.read_quant(str(out_dir / "quant.csv"))) == 1  # reader keeps last row per hash



def test_unreadable_checkpoint_gets_failed_row_and_batch_continues(checkpoint_dir):
    out_dir, data, row = checkpoint_dir
    (out_dir / "ckpt" / "0000000000.pt").write_bytes(b"truncated")  # sorts first
    cli(out_dir, data)
    df = quantize.read_quant(str(out_dir / "quant.csv"))
    status = dict(zip(df.config_hash, df.status, strict=True))
    assert status["0000000000"].startswith("load failed") and status[row["config_hash"]] == "ok"


def test_numeric_looking_hash_survives_csv_roundtrip(tmp_path):
    path = str(tmp_path / "quant.csv")
    pd.DataFrame([dict.fromkeys(quantize.QUANT_COLS) | dict(config_hash="0123456789", calib_method="minmax",
                                                          calib_n=256, status="ok")]).to_csv(path, index=False)
    assert quantize.read_quant(path).config_hash.tolist() == ["0123456789"]
