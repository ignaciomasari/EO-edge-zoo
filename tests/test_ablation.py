from pathlib import Path

import pandas as pd
import pytest
import yaml

from eo_edge_zoo.ablation import BASE, AblationSpec, delta_table, deltas, read_curves, resolve, results
from eo_edge_zoo.config import load_config
from eo_edge_zoo.grid import Rule
from eo_edge_zoo.results import log_row

REPO = Path(__file__).parents[1]
DEFAULT = str(REPO / "configs" / "default.yaml")


def ablation_file(tmp_path, factors, grid=None):
    path = tmp_path / "ablation.yaml"
    path.write_text(yaml.safe_dump({"base": DEFAULT, "set": {"mode": "ft", "out_dir": str(tmp_path)},
                                    "grid": grid or {"backbone": ["resnet50", "vit_s16"], "seed": [0, 1]},
                                    "factors": factors}, sort_keys=False))
    return str(path)


# --- expansion


def test_one_base_run_plus_one_run_per_variant_for_each_base_run(tmp_path):
    spec = AblationSpec.load(ablation_file(tmp_path, {"optimizer": {"adam": {"optimizer": "adam"}},
                                                      "lr": {"x2": {"lr": "x2"}, "x0.5": {"lr": "x0.5"}}}))
    runs = spec.expand()
    assert len(runs) == 2 * 2 * (1 + 3)
    first = runs[:4]
    assert [(run.factor, run.variant) for run in first] == [(BASE, BASE), ("optimizer", "adam"), ("lr", "x2"),
                                                            ("lr", "x0.5")]
    assert [run.cfg.lr for run in first] == pytest.approx([2e-4, 2e-4, 4e-4, 1e-4])
    assert first[1].cfg.optimizer == "adam" and len({run.run_id for run in runs}) == len(runs)
    assert spec.changed_keys == ["optimizer", "lr"]


def test_relative_values_follow_each_pairs_rules_and_variants_win_over_rules(tmp_path):
    spec = AblationSpec.load(ablation_file(tmp_path, {"lr": {"x2": {"lr": "x2"}}, "wd": {"wd0": {"wd": 0.0}}}))
    spec = spec.with_rules([Rule({"backbone": "vit_s16"}, {"lr": 5e-4, "wd": 0.1})])
    by_key = {(run.cfg.backbone, run.cfg.seed, run.variant): run.cfg for run in spec.expand()}
    assert by_key[("vit_s16", 0, BASE)].lr == 5e-4 and by_key[("vit_s16", 0, "x2")].lr == pytest.approx(1e-3)
    assert by_key[("resnet50", 0, "x2")].lr == pytest.approx(4e-4)
    assert by_key[("vit_s16", 1, "wd0")].wd == 0.0 and by_key[("vit_s16", 1, "x2")].wd == 0.1


def test_variant_equal_to_base_is_skipped(tmp_path):
    spec = AblationSpec.load(ablation_file(tmp_path, {"stochastic_depth": {"dp0": {"drop_path_rate": 0.0},
                                                                           "dp0.1": {"drop_path_rate": 0.1}}},
                                           grid={"seed": [0]}))
    assert [run.variant for run in spec.expand()] == [BASE, "dp0.1"]


def test_relative_epochs_use_resolved_epochs():
    cfg = load_config(None, ["frac=0.01"])  # epochs from epochs_by_frac: 200
    assert resolve(cfg, "epochs", "x0.5") == 100 and resolve(cfg, "bs", "x2") == 128
    assert resolve(cfg, "aug", "none") == "none" and resolve(cfg, "lr", 1e-3) == 1e-3


def test_repo_ablation_config_expands():
    runs = AblationSpec.load(str(REPO / "configs" / "ablation.yaml")).expand()
    assert len({run.run_id for run in runs}) == len(runs) > 100
    assert {run.cfg.frac for run in runs} == {0.1} and all(run.cfg.diagnostics for run in runs)


# --- analysis


def logged(tmp_path, top1_by_variant):
    """Ablation runs with results rows whose top1_test is given per (variant, seed)."""
    spec = AblationSpec.load(ablation_file(tmp_path, {"lr": {"x2": {"lr": "x2"}}, "aug": {"none": {"aug": "none"}}},
                                           grid={"backbone": ["resnet50"], "seed": [0, 1]}))
    runs = spec.expand()
    for run in runs:
        top1 = top1_by_variant.get((run.variant, run.cfg.seed))
        if top1 is not None:
            log_row(run.cfg.results_csv, dict(backbone="resnet50", init="imagenet_rgb", mode="ft", frac=0.1,
                                              seed=run.cfg.seed, top1_test=top1, config_hash=run.run_id))
    return results(runs, spec.changed_keys)


def test_deltas_are_seed_paired_against_the_base_run(tmp_path):
    frame = logged(tmp_path, {(BASE, 0): 0.90, (BASE, 1): 0.80, ("x2", 0): 0.92, ("x2", 1): 0.84,
                              ("none", 0): 0.85})  # aug=none seed 1 not finished
    d = deltas(frame).set_index("variant")
    assert d.loc["x2", "mean"] == pytest.approx(3.0) and d.loc["x2", "std"] == pytest.approx(1.4142, abs=1e-3)
    assert d.loc["none", "mean"] == pytest.approx(-5.0) and d.loc["none", "n"] == 1
    assert set(frame.columns) >= {"lr", "aug", "factor", "variant", "top1_test"}
    table = delta_table(frame)
    assert table.loc[(BASE, "top1_test (absolute)"), "resnet50 imagenet_rgb"] == "85.0 ± 7.1"
    assert table.loc[("lr", "x2"), "resnet50 imagenet_rgb"] == "3.0 ± 1.4"


def test_read_curves_merges_lr_columns(tmp_path):
    run_dir = tmp_path / "runs" / "abc"
    run_dir.mkdir(parents=True)
    pd.DataFrame({"step": [0, 10], "lr-AdamW/pg1": [1e-3, 5e-4], "lr-AdamW/pg2": [1e-4, 5e-5],
                  "train_loss": [2.0, 1.0]}).to_csv(run_dir / "metrics.csv", index=False)
    curves = read_curves(str(tmp_path), "abc")
    assert curves.lr.tolist() == [1e-3, 5e-4] and "lr-AdamW/pg1" not in curves
    assert read_curves(str(tmp_path), "missing") is None


def test_plots_render_from_results_and_curves(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from eo_edge_zoo.ablation import curves, plot_curves, plot_overview, plot_sweep

    frame = logged(tmp_path, {(BASE, 0): 0.90, (BASE, 1): 0.80, ("x2", 0): 0.92, ("x2", 1): 0.84})
    for row in frame.itertuples():
        run_dir = tmp_path / "runs" / row.config_hash
        run_dir.mkdir(parents=True)
        pd.DataFrame({"step": [0, 10, 20], "epoch": [0, 0, 1], "lr-AdamW": [1e-4, 2e-4, 1e-4],
                      "train_loss": [2.0, 1.5, 1.0], "grad_norm": [3.0, 2.0, 1.0],
                      "val_top1": [None, None, 0.8]}).to_csv(run_dir / "metrics.csv", index=False)
    assert plot_overview(deltas(frame)) is not None
    assert plot_curves(curves(frame, "lr"), ["lr", "train_loss", "grad_norm", "val_top1"]) is not None
    assert plot_sweep(frame, "lr", "lr") is not None
