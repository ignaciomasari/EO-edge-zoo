"""PTQ fixes (CLE, AdaRound, bias correction), the fake-quant diagnosis and an end-to-end run on a tiny checkpoint."""
import pandas as pd
import pytest
import timm
import torch

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from test_quantize import checkpoint_dir  # noqa: E402, F401  (fixture)

from eo_edge_zoo import ptq_fixes as pf  # noqa: E402
from eo_edge_zoo.quantize import QuantConfig  # noqa: E402


def tiny_resnet(seed=0):
    """resnet18 with random, non-trivial BatchNorm statistics, so folding and equalization have work to do."""
    torch.manual_seed(seed)
    model = timm.create_model("resnet18", pretrained=False, num_classes=3).eval()
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.running_mean.uniform_(-0.5, 0.5)
            module.running_var.uniform_(0.2, 3.0)
            module.weight.data.uniform_(0.05, 4.0)  # spread channel ranges, as CLE expects to find
            module.bias.data.uniform_(-0.3, 0.3)
    return model


def images(n=16, seed=1):
    return torch.randn(n, 3, 32, 32, generator=torch.Generator().manual_seed(seed))


def test_variant_names_are_canonical():
    assert pf.canonical("bc+cle") == "cle+bc" and pf.canonical("none") == "none"
    assert pf.canonical("adaround+bc+cle") == "cle+adaround+bc"
    with pytest.raises(ValueError):
        pf.canonical("cle+smoothquant")


def test_folding_and_equalization_keep_the_fp32_function():
    model, x = tiny_resnet(), images()
    with torch.no_grad():
        expected = model(x)
        fixed = pf.folded(model)
        assert torch.allclose(fixed(x), expected, rtol=1e-4, atol=1e-4)
        assert pf.equalize(fixed) == 8 * 1  # resnet18: 8 basic blocks, one conv1 -> conv2 pair each
        assert torch.allclose(fixed(x), expected, rtol=1e-3, atol=1e-3)
    a, b = fixed.get_submodule("layer1.0.conv1"), fixed.get_submodule("layer1.0.conv2")
    r1, r2 = a.weight.abs().flatten(1).amax(1), b.weight.abs().transpose(0, 1).flatten(1).amax(1)
    assert torch.allclose(r1, r2, rtol=1e-3)  # equalized ranges


def test_adaround_stays_on_the_int8_grid_and_beats_nearest_rounding():
    torch.manual_seed(0)
    layer = torch.nn.Conv2d(8, 16, 3, padding=1)
    x = torch.randn(64, 8, 8, 8)
    with torch.no_grad():
        target = layer(x)
        nearest = layer._conv_forward(x, pf.quantize_weight(layer.weight), layer.bias)
    original = pf.adaround_layer(layer, x, pf.AdaRoundConfig(iters=300, batch_size=16))
    scale = pf.weight_scale(original)
    w_int = layer.weight.detach() / scale
    assert torch.allclose(w_int, w_int.round(), atol=1e-4)  # on the grid
    assert torch.equal(w_int.abs().flatten(1).amax(1).round(), torch.full((16,), 127.0))  # ORT scale unchanged
    assert torch.equal(pf.quantize_weight(layer.weight.detach()), layer.weight.detach())  # ORT keeps the weights
    assert ((w_int - original / scale).abs() <= 1 + 1e-4).all()  # each weight rounded down or up only
    with torch.no_grad():
        learned = layer(x)
    assert (learned - target).pow(2).mean() < (nearest - target).pow(2).mean()


def test_bias_correction_removes_the_mean_output_shift_of_quantized_weights():
    model, calib = tiny_resnet(), images(32)
    fixed = pf.folded(model)
    first = fixed.get_submodule("conv1")
    w_ref = first.weight.detach().clone()

    def shift():
        with torch.no_grad():
            return pf._run(first, calib, pf.quantize_weight(first.weight), first.bias) \
                - pf._run(first, calib, w_ref, first.bias.detach())

    before = shift().mean((0, 2, 3)).abs().max()
    bias_before = first.bias.detach().clone()
    pf.bias_correction(fixed, calib, batch_size=8)
    corrected = pf._run(first, calib, pf.quantize_weight(first.weight), first.bias).detach() \
        - pf._run(first, calib, w_ref, bias_before)
    assert corrected.mean((0, 2, 3)).abs().max() < 1e-5 < before


def test_fake_quant_float_mode_is_exact_and_activation_points_cover_the_residual_adds():
    model, calib = tiny_resnet(), images(16)
    splits = {"test": lambda: iter([calib.numpy()])}
    qcfg = QuantConfig("percentile", percentile=99.9)
    with torch.no_grad():
        expected = model(calib).argmax(1).numpy()
    assert (pf.fake_quant_predictions(model, "float", calib, splits, qcfg)["test"] == expected).all()
    fixed = pf.folded(model)
    assert len(pf._add_fed_relus(fixed)) == 8  # one residual add per basic block
    acts = pf.ActivationQuant(fixed, "all", 99.9)
    assert len(acts.points) == 2 * len(pf._layers(fixed)) + 8
    acts.remove()
    for mode in ("weights", "activations", "both"):
        preds = pf.fake_quant_predictions(model, mode, calib, splits, qcfg)["test"]
        assert preds.shape == expected.shape


def test_stages_run_end_to_end_and_tables_build(checkpoint_dir, tmp_path):  # noqa: F811
    out_dir, data, _ = checkpoint_dir
    spec = pf.PtqFixSpec(str(out_dir / "ckpt"), str(tmp_path), str(tmp_path / "onnx"), "resnet50", "s2_ssl",
                         QuantConfig("percentile", percentile=99.9, calib_n=16, calib_seed=0),
                         ["none", "cle+adaround+bc"], [],
                         adaround=pf.AdaRoundConfig(iters=3, batch_size=4))
    runner = pf.Runner(spec)
    runner._data = data
    diag = runner.run("diagnose")
    assert set(diag["mode"]) == set(pf.DIAG_MODES) and (diag.status == "ok").all()
    assert diag.set_index("mode").agree["float"] == 1.0
    fixes = runner.run("fixes")
    assert len(fixes) == 2 and (fixes.status == "ok").all(), fixes.status.tolist()
    none = fixes.set_index("variant").loc["none"]
    assert none.top1_test_fp32 == pytest.approx(none.top1_test_ref, abs=1e-3)  # folding changes nothing
    assert runner.best_variant() in spec.variants
    assert len(runner.run("fixes")) == 2  # resumable: nothing redone
    assert not pf.diagnosis_table(diag).empty
    assert set(pf.variants_table(fixes, spec.quant.name).index.get_level_values("variant")) == set(spec.variants)
    assert len(pf.ladder_table(fixes, spec.variants, spec.quant.name)) == 2
    cached = list((tmp_path / "onnx").glob("*_cle-adaround-bc_fixed.pt"))
    assert len(cached) == 1  # the fixed model is reused by the mixed stage
    assert isinstance(pd.read_csv(spec.fixes_csv), pd.DataFrame)


def test_mixed_stage_runs_modelopt_on_none_and_the_best_variant(checkpoint_dir, tmp_path):  # noqa: F811
    pytest.importorskip("modelopt.torch.quantization")
    out_dir, data, _ = checkpoint_dir
    spec = pf.PtqFixSpec(str(out_dir / "ckpt"), str(tmp_path), str(tmp_path / "onnx"), "resnet50", "s2_ssl",
                         QuantConfig("percentile", percentile=99.9, calib_n=16, calib_seed=0), ["none", "cle"],
                         [8.0, 12.0])
    runner = pf.Runner(spec)
    runner._data = data
    with pytest.raises(RuntimeError, match="fixes stage"):
        runner.run("mixed")
    runner.run("fixes")
    frame = runner.run("mixed")
    mixed = frame[frame.quant_config.str.startswith("mtq_")]
    assert (mixed.status == "ok").all(), mixed.status.tolist()
    assert set(mixed.variant) == {"none", runner.best_variant()}
    assert set(mixed.quant_config) == {c.name for c in spec.mixed_configs()}
    assert not pf.mixed_table(frame, spec).empty

    # float layer names are the names layer_macs gives, so their MACs share can be looked up
    ckpt = pf.load_checkpoint(runner.ckpts[0])
    macs = pf.layer_macs(ckpt.model, pf._calib(data, ckpt, spec.quant)[:1])
    assert (macs > 0).all() and len(macs) == len(pf._layers(ckpt.model))
    floats = mixed[mixed.quant_config == "mtq_b12_n16_s0"].excluded_nodes.str.split(";").explode()
    assert floats.notna().all() and set(floats) <= set(macs.index)
    assert "float MACs %" in pf.mixed_table(frame, spec, macs=macs).columns
    table = pf.float_layers_table(frame, spec, macs, init="s2_ssl")
    assert list(table.columns[:1]) == ["MACs %"] and set(table.index) == set(floats)


def test_mixed_variants_in_the_spec_replace_the_default():
    spec = pf.PtqFixSpec.load(pf.os.path.join(pf.os.path.dirname(__file__), "..", "configs", "resnet_ptq_fixes.yaml"))
    assert spec.mixed_variants == ["none"] and 8.1 in spec.effective_bits


def test_layer_patterns_must_match():
    layers = ["conv1", "layer1.0.conv1", "layer1.0.conv2", "layer1.1.conv1", "fc"]
    assert pf.match_layers(["layer1.0.*", "conv1"], layers) == ["conv1", "layer1.0.conv1", "layer1.0.conv2"]
    with pytest.raises(ValueError, match="layer9"):
        pf.match_layers(["conv1", "layer9.*"], layers)


def test_exclude_stage_keeps_the_named_layers_in_float(checkpoint_dir, tmp_path):  # noqa: F811
    import glob

    import onnx

    out_dir, data, _ = checkpoint_dir
    spec = pf.PtqFixSpec(str(out_dir / "ckpt"), str(tmp_path), str(tmp_path / "onnx"), "resnet50", "s2_ssl",
                         QuantConfig("percentile", percentile=99.9, calib_n=16, calib_seed=0), ["none"], [],
                         exclude_sets={"stem": ["conv1"], "stem_l1.0": ["conv1", "layer1.0.*"]})
    runner = pf.Runner(spec)
    runner._data = data
    frame = runner.run("exclude")
    rows = frame[frame.quant_config.str.contains("_x-")]
    assert (rows.status == "ok").all(), rows.status.tolist()
    assert set(rows.quant_config) == {spec.exclude_name("stem"), spec.exclude_name("stem_l1.0")}
    assert set(rows[rows.quant_config == spec.exclude_name("stem")].excluded_nodes) == {"conv1"}
    # in the INT8 model the stem conv reads its float weight directly; every other conv reads a dequantized one
    path = next(p for p in glob.glob(str(tmp_path / "onnx" / "*_int8_*_x-stem.onnx")))
    convs = {n.input[1]: n for n in onnx.load(path).graph.node if n.op_type == "Conv"}
    assert "conv1.weight" in convs
    assert not any(name.endswith(".weight") for name in convs if name != "conv1.weight")
    assert runner.run("exclude") is not None  # resumes: nothing left to do
    table = pf.exclude_table(runner.fixes(), spec)
    assert list(table.loc["s2_ssl"].index) == ["stem", "stem_l1.0"]  # no "(none)" row: the fixes stage did not run
