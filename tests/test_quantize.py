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
    assert saved.top1_val_fp32 > 0 and 0 <= saved.top1_val_int8 <= 1 and saved.quant_config == "minmax_all_n16_s0_k0"
    for name in ("fp32", "int8_minmax_all_n16_s0_k0"):
        assert (out_dir / "onnx" / f"{row['config_hash']}_{name}.onnx").is_file()


def test_rerun_skips_done_checkpoints(checkpoint_dir, monkeypatch):
    out_dir, data, _ = checkpoint_dir
    cli(out_dir, data)
    monkeypatch.setattr(quantize, "export_fp32", lambda *a, **k: pytest.fail("done checkpoint re-exported"))
    cli(out_dir, data)
    assert len(pd.read_csv(out_dir / "quant.csv")) == 1
    monkeypatch.undo()
    # another config = new quantization, kept side by side; the FP32 export and predictions are reused
    monkeypatch.setattr(quantize, "export_fp32", lambda *a, **k: pytest.fail("FP32 export not reused"))
    cli(out_dir, data, "--method", "percentile")
    df = quantize.read_quant(str(out_dir / "quant.csv"))
    assert sorted(df.calib_method) == ["minmax", "percentile"] and (df.status == "ok").all()
    assert df.set_index("calib_method").calib_percentile.percentile == quantize.DEFAULT_PERCENTILE
    assert df.top1_test_fp32.nunique() == 1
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


def test_quant_config_names_parse_and_roundtrip():
    qcfg = quantize.QuantConfig.from_calib("p99.99", ops="compute", calib_n=1024, calib_seed=2, exclude_k=3)
    assert (qcfg.method, qcfg.percentile, qcfg.calib) == ("percentile", 99.99, "p99.99")
    assert qcfg.name == "p99.99_compute_n1024_s2_k3" and qcfg.op_types == ["Conv", "MatMul", "Gemm"]
    assert quantize.QuantConfig.from_row(qcfg.columns()) == qcfg
    legacy = quantize.QuantConfig(calib_seed=None)
    assert legacy.name == "minmax_all_n256_sckpt_k0" and quantize.QuantConfig.from_row(legacy.columns()) == legacy
    assert quantize.QuantConfig("percentile").percentile == quantize.DEFAULT_PERCENTILE
    for bad in (dict(method="kl"), dict(ops="some"), dict(method="minmax", percentile=99.0), dict(exclude_k=-1)):
        with pytest.raises(ValueError):
            quantize.QuantConfig(**bad)


def readers_of_dequantized(path):
    """op types of the (non Q/DQ) nodes that read a DequantizeLinear output, by node name."""
    graph = onnx.load(path).graph
    dequantized = {node.output[0] for node in graph.node if node.op_type == "DequantizeLinear"}
    return {node.name: node.op_type for node in graph.node
            if node.op_type not in ("QuantizeLinear", "DequantizeLinear") and set(node.input) & dequantized}


def quantized_tensors(path):
    return {node.input[0] for node in onnx.load(path).graph.node if node.op_type == "QuantizeLinear"}


def toy_onnx(tmp_path):
    model = trained_toy_net()
    return quantize.export_fp32(model, separable()[0][:1], str(tmp_path / "m_fp32.onnx")), separable(seed=2)[0][:64].numpy()


def test_compute_ops_only_quantizes_conv_matmul_gemm_inputs(tmp_path):
    fp32, calib = toy_onnx(tmp_path)
    int8 = quantize.quantize_int8(fp32, str(tmp_path / "m_int8.onnx"), calib, "entropy",
                                  op_types=["Conv", "MatMul", "Gemm"])
    ops = set(readers_of_dequantized(int8).values())
    assert ops and ops <= {"Conv", "MatMul", "Gemm"}


def test_sqnr_ranks_quantized_tensors_and_excluding_their_readers_keeps_them_float(tmp_path):
    fp32, calib = toy_onnx(tmp_path)
    int8 = quantize.quantize_int8(fp32, str(tmp_path / "m_int8.onnx"), calib)
    sqnr = quantize.activation_sqnr(int8, calib[:8], batch_size=3)
    assert len(sqnr) >= 2 and sqnr.sqnr_db.is_monotonic_increasing
    assert (sqnr.sqnr_db > 10).all()  # 8-bit rounding of a calibrated range: far above noise level
    readers = readers_of_dequantized(int8)
    assert {name for names in sqnr.consumers if names for name in names.split(";")} <= set(readers)
    worst = sqnr[sqnr.consumers != ""].iloc[0]
    assert set(quantize.worst_nodes(sqnr, 1)) == set(worst.consumers.split(";"))
    excluded = quantize.worst_nodes(sqnr, 1, producers=True)  # all ops: the producer quantizes its output too
    assert worst.tensor in quantized_tensors(int8)
    kept = quantize.quantize_int8(fp32, str(tmp_path / "m_int8_x1.onnx"), calib, nodes_to_exclude=excluded)
    assert worst.tensor not in quantized_tensors(kept)


def test_calibration_seed_changes_the_draw_and_none_follows_the_checkpoint_seed(checkpoint_dir):
    out_dir, data, _ = checkpoint_dir
    assert not (quantize.calib_idx(data, 8, seed=0) == quantize.calib_idx(data, 8, seed=1)).all()
    assert (quantize.calib_idx(data, 16, seed=3)[:8] == quantize.calib_idx(data, 8, seed=3)).all()  # nested draws
    cli(out_dir, data, "--calib-seed", "ckpt")
    cli(out_dir, data, "--calib-seed", "1")
    df = quantize.read_quant(str(out_dir / "quant.csv"))
    assert sorted(df.quant_config) == ["minmax_all_n16_s1_k0", "minmax_all_n16_sckpt_k0"]
    assert df.calib_seed.isna().sum() == 1


def test_exclude_k_keeps_worst_layers_float_and_saves_sqnr(checkpoint_dir):
    out_dir, data, row = checkpoint_dir
    cli(out_dir, data, "--ops", "compute", "--exclude-k", "2")
    saved = quantize.read_quant(str(out_dir / "quant.csv")).iloc[0]
    assert saved.status == "ok" and saved.exclude_k == 2 and saved.quant_ops == "compute"
    excluded = saved.excluded_nodes.split(";")
    onnx_dir = out_dir / "onnx"
    plain = onnx_dir / f"{row['config_hash']}_int8_minmax_compute_n16_s0_k0.onnx"
    assert plain.is_file() and (onnx_dir / f"{plain.stem}_sqnr.csv").is_file()
    kept = onnx_dir / f"{row['config_hash']}_int8_minmax_compute_n16_s0_k2.onnx"
    worst = pd.read_csv(onnx_dir / f"{plain.stem}_sqnr.csv").dropna(subset=["consumers"]).tensor.head(2)
    assert len(excluded) >= 2 and len(worst) == 2
    assert set(worst) <= quantized_tensors(str(plain)) and not set(worst) & quantized_tensors(str(kept))


def test_old_quant_csv_is_migrated_and_keeps_its_rows(checkpoint_dir):
    out_dir, data, _ = checkpoint_dir
    old_cols = ["config_hash", "task", "backbone", "init", "frac", "seed", "in_chans", "img_size", "calib_n",
                "calib_method", "top1_test_torch", "top1_test_fp32", "top1_test_int8", "int8_drop_pp", "int8_agree",
                "fp32_MB", "int8_MB", "ort_fp32_ms", "ort_int8_ms", "ort_threads", "cpu", "status"]
    pd.DataFrame([dict.fromkeys(old_cols) | dict(config_hash="0123456789", calib_method="percentile", calib_n=256,
                                                 seed=2, top1_test_int8=0.5, status="ok")]).to_csv(
        out_dir / "quant.csv", index=False)
    legacy = quantize.read_quant(str(out_dir / "quant.csv")).iloc[0]
    assert (legacy.quant_config, legacy.quant_ops, legacy.calib_percentile) == (
        "p99.999_all_n256_sckpt_k0", "all", quantize.DEFAULT_PERCENTILE)
    assert (legacy.ort_device, legacy.calib_batch) == ("cpu", 16)  # how rows were made before these columns
    cli(out_dir, data)
    assert list(pd.read_csv(out_dir / "quant.csv", nrows=0).columns) == quantize.QUANT_COLS
    assert list(pd.read_csv(out_dir / "quant.csv.bak").columns) == old_cols  # original kept
    df = quantize.read_quant(str(out_dir / "quant.csv"))
    assert len(df) == 2 and df.set_index("config_hash").top1_test_int8["0123456789"] == 0.5


def test_unknown_or_unavailable_device_is_refused_before_any_job(checkpoint_dir, monkeypatch):
    import onnxruntime as ort

    with pytest.raises(ValueError):
        quantize.ort_providers("tpu")
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    out_dir, data, _ = checkpoint_dir
    with pytest.raises(RuntimeError, match="onnxruntime-gpu"):
        cli(out_dir, data, "--device", "cuda")
    assert not (out_dir / "quant.csv").exists()


def test_cuda_listed_but_not_loadable_is_refused(monkeypatch):
    import onnxruntime as ort

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(ort, "preload_dlls", lambda: None, raising=False)
    quantize._check_cuda_loads.cache_clear()
    with pytest.raises(RuntimeError, match="could not load"):  # this CPU-only ORT falls back to CPU, like missing libs
        quantize.ort_providers("cuda")
    quantize._check_cuda_loads.cache_clear()


def test_calibration_batch_size_leaves_minmax_ranges_unchanged(tmp_path):
    fp32, calib = toy_onnx(tmp_path)
    scales = lambda path: {i.name: onnx.numpy_helper.to_array(i) for i in onnx.load(path).graph.initializer
                           if i.name.endswith("_scale")}
    small = scales(quantize.quantize_int8(fp32, str(tmp_path / "bs4.onnx"), calib, batch_size=4))
    large = scales(quantize.quantize_int8(fp32, str(tmp_path / "bs16.onnx"), calib, batch_size=16))
    assert small and small.keys() == large.keys()
    for name, value in small.items():
        assert value == pytest.approx(large[name]), name


def test_calibration_in_strides_gives_the_same_minmax_ranges_as_one_pass(tmp_path, monkeypatch):
    fp32, calib = toy_onnx(tmp_path)
    strided = quantize.quantize_int8(fp32, str(tmp_path / "strided.onnx"), calib, batch_size=8)
    monkeypatch.setattr(quantize._CalibReader, "__len__", lambda self: 1)  # one stride holding every batch
    monkeypatch.setattr(quantize._CalibReader, "set_range",
                        lambda self, start_index, end_index: setattr(self, "_next", iter(self.batches)))
    one_pass = quantize.quantize_int8(fp32, str(tmp_path / "one_pass.onnx"), calib, batch_size=8)
    scales = lambda path: {i.name: onnx.numpy_helper.to_array(i) for i in onnx.load(path).graph.initializer
                           if i.name.endswith("_scale")}
    expected = scales(one_pass)
    assert expected and scales(strided).keys() == expected.keys()
    for name, value in scales(strided).items():
        assert value == pytest.approx(expected[name]), name


def test_modelopt_config_is_named_validated_and_roundtrips():
    qcfg = quantize.QuantConfig(engine="modelopt", calib_n=64)
    assert (qcfg.effective_bits, qcfg.ops, qcfg.name) == (quantize.DEFAULT_EFFECTIVE_BITS, "compute", "mtq_b8.5_n64_s0")
    assert quantize.QuantConfig.from_row(qcfg.columns()) == qcfg
    assert quantize.QuantConfig().name == "minmax_all_n256_s0_k0"  # ort default unchanged
    for bad in (dict(engine="trt"), dict(effective_bits=9.0), dict(engine="modelopt", effective_bits=4.0),
                dict(engine="modelopt", method="entropy"), dict(engine="modelopt", exclude_k=1)):
        with pytest.raises(ValueError):
            quantize.QuantConfig(**bad)


def bn_toy_net():
    """Conv -> BN -> ReLU -> Linear, trained on separable() with BN statistics updated."""
    x, y = separable()
    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                          nn.Flatten(), nn.Linear(8, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(200):
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
    return model.eval()


def test_fold_batchnorm_keeps_outputs_and_leaves_model_alone():
    model, x = bn_toy_net(), separable(seed=1)[0]
    folded = quantize.fold_batchnorm(model)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in folded.modules())
    assert any(isinstance(m, nn.BatchNorm2d) for m in model.modules())  # original untouched
    with torch.no_grad():
        assert torch.allclose(folded(x), model(x), atol=1e-5)


def test_modelopt_int8_is_qdq_and_keeps_predictions(tmp_path):
    pytest.importorskip("modelopt.torch.quantization")
    model, (x, y) = bn_toy_net(), separable(seed=1)
    calib_x, calib_y = separable(seed=2)
    path = str(tmp_path / "m_mtq.onnx")
    float_layers = quantize.quantize_modelopt(model, calib_x[:64].numpy(), calib_y[:64], path, effective_bits=8.0)
    assert float_layers == []  # 8 bits: every conv/linear in INT8
    ops = [node.op_type for node in onnx.load(path).graph.node]
    assert {"QuantizeLinear", "DequantizeLinear"} <= set(ops) and "BatchNormalization" not in ops
    preds = quantize.predict(path, x.numpy())
    with torch.no_grad():
        assert (preds == model(x).argmax(1).numpy()).mean() >= 0.95
    assert (preds == y.numpy()).mean() >= 0.9
    all_float = quantize.quantize_modelopt(model, calib_x[:64].numpy(), calib_y[:64], str(tmp_path / "f.onnx"), 16.0)
    assert len(all_float) == 2  # 16 bits: nothing has to be quantized


def test_cli_modelopt_engine_adds_its_own_row(checkpoint_dir):
    pytest.importorskip("modelopt.torch.quantization")
    out_dir, data, row = checkpoint_dir
    cli(out_dir, data, "--engine", "modelopt", "--effective-bits", "9")
    saved = quantize.read_quant(str(out_dir / "quant.csv")).iloc[0]
    assert (saved.status, saved.quant_engine, saved.effective_bits, saved.quant_config) == (
        "ok", "modelopt", 9.0, "mtq_b9_n16_s0")
    assert 0 <= saved.top1_test_int8 <= 1 and saved.ort_int8_ms > 0
    assert (out_dir / "onnx" / f"{row['config_hash']}_int8_mtq_b9_n16_s0.onnx").is_file()
