import os

import pandas as pd
import pytest
import timm
import torch

import eo_edge_zoo.models as bm
from eo_edge_zoo.config import load_config
from eo_edge_zoo.results import RESULT_COLS, read_results
from eo_edge_zoo.train import lr_lambda, main, make_optimizer, param_groups


# --- warmup -> cosine (values from notebook formula, worked by hand)
@pytest.mark.parametrize("step,expected", [
    (0, 0.1),        # (0+1)/10
    (9, 1.0),        # last warmup step
    (10, 1.0),       # cosine start
    (55, 0.5),       # midpoint of 90 cosine steps
    (100, 0.0),      # end
])
def test_lr_warmup_then_cosine(step, expected):
    assert lr_lambda(step, warmup_steps=10, total=100) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("sched,step,expected", [
    ("linear", 10, 1.0), ("linear", 55, 0.5), ("linear", 100, 0.0),
    ("constant", 10, 1.0), ("constant", 99, 1.0),
    ("constant", 4, 0.5),  # warmup applies to every schedule
])
def test_lr_linear_and_constant_schedules(sched, step, expected):
    assert lr_lambda(step, warmup_steps=10, total=100, sched=sched) == pytest.approx(expected, abs=1e-9)


# --- weight decay groups


def test_no_weight_decay_on_norm_bias_and_vit_tokens():
    model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=3, img_size=32)
    decay, no_decay = param_groups(model, wd=0.05)
    assert decay["weight_decay"] == 0.05 and no_decay["weight_decay"] == 0.0
    names = {id(param): name for name, param in model.named_parameters()}
    no_decay_names = {names[id(param)] for param in no_decay["params"]}
    decay_names = {names[id(param)] for param in decay["params"]}
    assert {"pos_embed", "cls_token", "norm.weight", "head.bias"} <= no_decay_names
    assert {"patch_embed.proj.weight", "head.weight"} <= decay_names
    assert len(no_decay_names) + len(decay_names) == len(names)


def test_wd_filter_off_decays_every_param():
    model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=3, img_size=32)
    decay, no_decay = param_groups(model, wd=0.05, wd_filter=False)
    assert len(decay["params"]) == len(list(model.parameters())) and no_decay["params"] == []


@pytest.mark.parametrize("arch", ["resnet50", "vit_small_patch16_224", "convnext_tiny"])
def test_layer_decay_scales_lr_down_toward_the_stem(arch):
    model = timm.create_model(arch, pretrained=False, num_classes=3)
    cfg = load_config(None, ["lr=1e-3", "layer_decay=0.75"])
    optimizer = make_optimizer(model, cfg)
    lr_of = {id(param): group["lr"] for group in optimizer.param_groups for param in group["params"]}
    params = dict(model.named_parameters())
    head = next(param for name, param in params.items() if name.endswith(("fc.weight", "head.weight", "head.fc.weight")))
    stem = next(iter(params.values()))
    assert lr_of[id(head)] == pytest.approx(1e-3) and lr_of[id(stem)] < 0.05 * 1e-3
    no_decay = {id(param) for group in optimizer.param_groups if group["weight_decay"] == 0 for param in group["params"]}
    assert all(id(param) in no_decay for param in params.values() if param.ndim <= 1)


@pytest.mark.parametrize("name,expected", [("adamw", torch.optim.AdamW), ("adam", torch.optim.Adam),
                                           ("sgd", torch.optim.SGD)])
def test_make_optimizer_picks_class_and_keeps_wd_groups(name, expected):
    model = timm.create_model("resnet18", pretrained=False, num_classes=3)
    optimizer = make_optimizer(model, load_config(None, [f"optimizer={name}", "wd=0.01"]))
    assert type(optimizer) is expected
    assert [group["weight_decay"] for group in optimizer.param_groups] == [0.01, 0.0]
    if name == "sgd":
        assert optimizer.defaults["momentum"] == 0.9 and optimizer.defaults["nesterov"]


# --- end-to-end: CLI -> Lightning fit -> one results row


def fake_eurosat(n=24, hw=16):
    generator = torch.Generator().manual_seed(0)
    make_split = lambda: (torch.randint(0, 4000, (n, 13, hw, hw), generator=generator, dtype=torch.int16),
                          torch.arange(n) % 10)
    return {"train": make_split(), "val": make_split(), "test": make_split()}


def test_cli_run_appends_one_ft_row(tmp_path):
    out = str(tmp_path / "results.csv")
    row = main(["--set", "backbone=resnet50", "init=s2_ssl", "frac=1.0", "seed=1", "epochs=2", "bs=8",
                "img_size=32", "pretrained=false", "accelerator=cpu", "precision=32-true",
                "num_workers=0", "progress=false", f"out_dir={tmp_path}"], data=fake_eurosat())
    df = read_results(out)
    assert list(df.columns) == RESULT_COLS and len(df) == 1
    saved = df.iloc[0]
    assert (saved.backbone, saved.init, saved["mode"], saved.frac, saved.seed, saved.in_chans) == ("resnet50", "s2_ssl", "ft", 1.0, 1, 13)
    assert (saved.n_train, saved.steps) == (24, 6)  # 24 // 8 * 2 epochs
    assert 0 <= saved.top1_val <= 1 and 0 <= saved.top1_test <= 1 and saved.final_loss > 0 and saved.train_time_s > 0
    assert row["top1_test"] == saved.top1_test


def test_diagnostics_log_grad_norm_drift_and_train_acc(tmp_path):
    row = main(["--set", "backbone=resnet50", "init=s2_ssl", "frac=1.0", "epochs=2", "bs=8", "img_size=32",
                "pretrained=false", "accelerator=cpu", "precision=32-true", "progress=false", "diagnostics=true",
                "val_every=1", "sched=linear", "optimizer=sgd", "layer_decay=0.8", f"out_dir={tmp_path}"],
               data=fake_eurosat())
    curves = pd.read_csv(tmp_path / "runs" / row["config_hash"] / "metrics.csv")
    for col in ("train_loss", "grad_norm", "train_acc", "weight_drift", "weight_drift_1d", "weight_drift_nd",
                "val_top1"):
        assert curves[col].notna().any(), col
    assert (curves.weight_drift.dropna() > 0).all() and (curves.grad_norm.dropna() > 0).all()
    assert any(col.startswith("lr-SGD") for col in curves)


# --- linear probe via same CLI


def lp_argv(tmp_path):
    return ["--set", "mode=lp", "backbone=resnet50", "init=s2_ssl", "frac=1.0", "seed=0", "img_size=32",
            "pretrained=false", "accelerator=cpu", "precision=32-true", "lp_epochs=3", "lp_wd_grid=[0.0, 0.01]",
            "progress=false", f"out_dir={tmp_path}"]


def test_lp_cli_writes_lp_row_and_caches_features(tmp_path, monkeypatch):
    row = main(lp_argv(tmp_path), data=fake_eurosat())
    df = read_results(str(tmp_path / "results.csv"))
    saved = df.iloc[0]
    assert (saved["mode"], saved.n_train, saved.in_chans) == ("lp", 24, 13)
    assert saved.lp_wd in (0.0, 0.01) and 0 <= saved.top1_val <= 1 and 0 <= saved.top1_test <= 1
    assert pd.isna(saved.steps) and saved.config_hash == row["config_hash"] and '"lp_epochs": 3' in saved.config
    assert any(f.startswith("feats_resnet50_s2_ssl") for f in os.listdir(tmp_path))

    def no_build(*a, **k):
        raise AssertionError("features should come from cache")
    monkeypatch.setattr(bm, "build", no_build)
    main(lp_argv(tmp_path) + ["seed=1"], data=fake_eurosat())
    assert len(read_results(str(tmp_path / "results.csv"))) == 2


# --- task routing: data, input bands, head size, metrics all come from the task
def four_band_task():
    from dataclasses import dataclass

    from eo_edge_zoo.tasks import ClassificationTask

    @dataclass(frozen=True)
    class FourBand(ClassificationTask):
        primary_metric = "acc"  # not top1 -> proves results use task's primary metric

        def load(self, root, num_workers=4):
            generator = torch.Generator().manual_seed(0)
            make_split = lambda: (torch.randint(0, 4000, (12, 4, 16, 16), generator=generator, dtype=torch.int16),
                                  torch.arange(12) % 3)
            return {split: make_split() for split in self.splits}

        def metrics(self, preds, targets):
            assert preds.max() < 3  # head has task's 3 classes
            return {"acc": 0.123, "top1": 0.9}
    return FourBand(name="four_band", num_classes=3, bands=("B02", "B03", "B04", "B08"))


@pytest.mark.parametrize("mode,init,chans", [("ft", "imagenet_13ch", 4), ("lp", "imagenet_rgb", 3)])
def test_custom_task_drives_data_bands_head_and_metrics(tmp_path, monkeypatch, mode, init, chans):
    from eo_edge_zoo.tasks import TASKS
    monkeypatch.setitem(TASKS, "four_band", four_band_task())
    row = main(["--set", "task=four_band", f"mode={mode}", "backbone=convnext_t", f"init={init}", "frac=1.0",
                "epochs=1", "bs=4", "lp_epochs=2", "img_size=32", "pretrained=false", "accelerator=cpu",
                "precision=32-true", "progress=false", f"out_dir={tmp_path}"])  # no data= -> task.load()
    assert (row["in_chans"], row["n_train"]) == (chans, 12)
    assert (row["top1_val"], row["top1_test"]) == pytest.approx((0.123, 0.123))  # Lightning logs float32


# --- checkpoint: saved weights rebuild the exact tested model
@pytest.mark.parametrize("backbone,init", [("resnet50", "s2_ssl"), ("convnext_t", "imagenet_13ch")])
def test_checkpoint_reproduces_logged_test_accuracy(tmp_path, backbone, init):
    from eo_edge_zoo.checkpoint import load_checkpoint

    data = fake_eurosat()
    row = main(["--set", f"backbone={backbone}", f"init={init}", "frac=1.0", "epochs=1", "bs=8", "img_size=32",
                "pretrained=false", "accelerator=cpu", "precision=32-true", "progress=false", "save_ckpt=true",
                f"out_dir={tmp_path}"], data=data)
    ckpt = load_checkpoint(str(tmp_path / "ckpt" / f"{row['config_hash']}.pt"))
    assert ckpt.config_hash == row["config_hash"] and ckpt.recipe["backbone"] == backbone
    assert ckpt.metrics["top1_test"] == row["top1_test"]
    x_test, y_test = data["test"]
    with torch.no_grad():
        preds = ckpt.model(bm.preprocess(x_test, ckpt.spec, False, ckpt.recipe["img_size"])).argmax(1)
    assert (preds == y_test).float().mean().item() == pytest.approx(row["top1_test"])


def test_no_checkpoint_by_default(tmp_path):
    main(["--set", "frac=1.0", "epochs=1", "bs=8", "img_size=32", "pretrained=false", "accelerator=cpu",
          "precision=32-true", "progress=false", f"out_dir={tmp_path}"], data=fake_eurosat())
    assert not (tmp_path / "ckpt").exists()
