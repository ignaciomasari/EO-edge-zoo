import json

import pytest
import yaml

from eo_edge_zoo.analysis import ft_lp_gap, paired_delta, summary, tag_by_grid
from eo_edge_zoo.config import config_hash, load_config, recipe
from eo_edge_zoo.results import log_row, read_results
from eo_edge_zoo.tasks import get_task


def row(top1, **overrides):
    """Results row as train.run writes it (config JSON + hash)."""
    cfg = load_config(None, [f"{key}={value}" for key, value in overrides.items()])
    return dict(backbone=cfg.backbone, init=cfg.init, mode=cfg.mode, frac=cfg.frac, seed=cfg.seed,
                in_chans=get_task(cfg.task).in_chans(cfg.init), top1_test=top1,
                config_hash=config_hash(cfg), config=json.dumps(recipe(cfg), sort_keys=True))


def results(tmp_path, rows):
    results_csv = str(tmp_path / "r.csv")
    for result_row in rows:
        log_row(results_csv, result_row)
    return read_results(results_csv)  # through CSV: as the notebook reads it


# --- summary table
def test_summary_splits_by_varied_hparam_not_by_resolved_epochs(tmp_path):
    df = results(tmp_path, [row(0.90, lr=2e-4, seed=0), row(0.92, lr=2e-4, seed=1),
                            row(0.80, lr=1e-3, seed=0), row(0.82, lr=1e-3, seed=1),
                            row(0.70, frac=0.01, lr=2e-4, seed=0)])  # 1% -> 200 epochs vs 50
    stats = summary(df)
    assert "lr" in stats.columns and "epochs" not in stats.columns
    got = stats.set_index(["frac", "lr"])
    assert got.loc[(0.1, 2e-4), "top1"] == pytest.approx(0.91) and got.loc[(0.1, 2e-4), "n"] == 2
    assert got.loc[(0.1, 1e-3), "top1"] == pytest.approx(0.81)
    assert len(stats) == 3


# --- paired deltas (same frac + seed = same subset)
def test_paired_delta_matches_seed_frac_and_recipe(tmp_path):
    S2, IN = dict(init="s2_ssl"), dict(init="imagenet_rgb")
    df = results(tmp_path, [row(0.95, seed=0, **S2), row(0.90, seed=0, **IN),
                            row(0.93, seed=1, **S2), row(0.91, seed=1, **IN),
                            row(0.99, seed=2, **S2),                            # unpaired -> ignored
                            row(0.50, seed=0, frac=0.01, **IN),                 # other frac
                            row(0.80, seed=0, lr=1e-3, **S2), row(0.85, seed=0, lr=1e-3, **IN)])
    delta = paired_delta(df, "init", "s2_ssl", "imagenet_rgb").set_index(["frac", "lr"])
    assert delta.loc[(0.1, 2e-4), "mean"] == pytest.approx(3.5) and delta.loc[(0.1, 2e-4), "n"] == 2  # (5 + 2) / 2 pp
    assert delta.loc[(0.1, 1e-3), "mean"] == pytest.approx(-5.0)
    assert len(delta) == 2


def test_ft_lp_gap_pairs_each_ft_recipe_with_lp_of_same_seed(tmp_path):
    df = results(tmp_path, [row(0.80, mode="lp", seed=0), row(0.84, mode="lp", seed=1),
                            row(0.95, seed=0), row(0.96, seed=1),
                            row(0.90, seed=0, drop_path_rate=0.1),
                            row(0.70, mode="lp", seed=0, frac=0.01)])  # no FT partner
    gap = ft_lp_gap(df).set_index("drop_path_rate")
    assert gap.loc[0.0, "mean"] == pytest.approx(13.5) and gap.loc[0.0, "n"] == 2  # (15 + 12) / 2
    assert gap.loc[0.1, "mean"] == pytest.approx(10.0) and gap.loc[0.1, "n"] == 1
    assert len(gap) == 2 and "lr" not in gap.columns


def test_explicit_var_pools_tuned_recipes(tmp_path):
    # tuned bake-off: each init its own lr -> auto split never pairs; split_by=[] pairs on seed only
    df = results(tmp_path, [row(0.95, init="s2_ssl", lr=1e-3), row(0.90, init="imagenet_rgb", lr=5e-4)])
    assert paired_delta(df, "init", "s2_ssl", "imagenet_rgb").empty
    delta = paired_delta(df, "init", "s2_ssl", "imagenet_rgb", split_by=[])
    assert delta["mean"].tolist() == pytest.approx([5.0]) and "lr" not in delta
    assert paired_delta(df, "lr", 1e-3, 5e-4, split_by=[]).empty  # different init -> no pair


# --- fixed vs tuned (rows tagged by which grid's hashes they match)
def test_tag_fixed_vs_tuned_side_by_side(tmp_path):
    from test_grid import DEFAULT

    def g(name, **extra):
        (tmp_path / name).write_text(yaml.safe_dump(
            {"base": DEFAULT, "set": {"frac": 0.1}, "grid": {"mode": ["lp", "ft"], "seed": [0, 1]}, **extra}))
        return str(tmp_path / name)
    grids = {"fixed": g("grid.yaml"),
             "tuned": g("tuned.yaml", rules=[{"when": {"backbone": "resnet50"}, "set": {"lr": 1e-3}}])}
    df = results(tmp_path, [row(0.80, mode="lp", seed=0), row(0.82, mode="lp", seed=1),   # in both grids
                            row(0.90, seed=0), row(0.92, seed=1),                          # fixed FT
                            row(0.94, seed=0, lr=1e-3), row(0.95, seed=1, lr=1e-3),        # tuned FT
                            row(0.99, seed=0, lr=5e-4)])                                   # sweep only
    tagged = tag_by_grid(df, grids)
    top1 = summary(tagged, split_by=["recipe"]).set_index(["mode", "recipe"]).top1
    assert top1.to_dict() == pytest.approx({("lp", "fixed"): 0.81, ("lp", "tuned"): 0.81,
                                         ("ft", "fixed"): 0.91, ("ft", "tuned"): 0.945})
    delta = paired_delta(tagged, "recipe", "tuned", "fixed", split_by=[]).set_index("mode")["mean"]
    assert delta.to_dict() == pytest.approx({"ft": 3.5, "lp": 0.0})


# --- edge metrics merge + latency Pareto
def test_summary_merges_edge_on_row_img_size_and_edge_params_win(tmp_path):
    import pandas as pd

    from eo_edge_zoo.analysis import EDGE_COLS
    df = results(tmp_path, [row(0.9, img_size=224, seed=0), row(0.8, img_size=64, seed=0)])
    bench = pd.DataFrame([dict(backbone="resnet50", in_chans=3, params_M=-1.0, infer_ips=100.0)])
    edge = pd.DataFrame([dict(backbone="resnet50", in_chans=3, img_size=img, params_M=23.5, macs_G=macs,
                              act_mem_MB=1.0, orin_fp16_est_ms=1.0, orin_int8_est_ms=0.5, ort_ms=ms, ort_p95_ms=ms)
                         for img, macs, ms in [(64, 0.3, 8), (224, 4.1, 60)]])
    stats = summary(df, bench, split_by=[], edge=edge).set_index("img_size")
    assert stats.loc[224, "macs_G"] == 4.1 and stats.loc[64, "ort_ms"] == 8
    assert (stats.params_M == 23.5).all() and (stats.infer_ips == 100).all()
    assert set(EDGE_COLS) <= set(stats.columns)


def test_pareto_lower_latency_is_better_when_not_maximize_x():
    import pandas as pd

    from eo_edge_zoo.analysis import pareto
    points = pd.DataFrame(dict(ort_ms=[10, 20, 30], top1=[0.90, 0.85, 0.95]))
    assert pareto(points, "ort_ms", maximize_x=False).ort_ms.tolist() == [10, 30]
    assert pareto(points, "ort_ms").ort_ms.tolist() == [30]


# --- INT8 table (quant.csv)
def test_quant_table_averages_seeds_and_skips_failed_rows():
    import pandas as pd

    from eo_edge_zoo.analysis import quant_table
    quant = pd.DataFrame([
        dict(backbone="resnet50", init="s2_ssl", frac=1.0, in_chans=13, img_size=224, quant_config="minmax_all_n256_s0_k0",
             seed=s, top1_test_fp32=f, top1_test_int8=i, int8_drop_pp=100 * (f - i),
             int8_agree=a, fp32_MB=90.0, int8_MB=23.0, ort_fp32_ms=30.0 + s, ort_int8_ms=20.0, status="ok")
        for s, f, i, a in [(0, 0.99, 0.98, 0.99), (1, 0.99, 0.97, 0.98)]] + [
        dict(backbone="vit_s16", init="s2_ssl", frac=1.0, in_chans=13, img_size=224, quant_config="minmax_all_n256_s0_k0",
             seed=0, top1_test_fp32=0.98, top1_test_int8=float("nan"),
             int8_drop_pp=float("nan"), int8_agree=float("nan"), status="quantize failed: boom")])
    table = quant_table(quant)
    resnet = table.loc[("resnet50", "s2_ssl", 1.0, 13, 224, "minmax_all_n256_s0_k0")]
    assert (resnet["FP32 %"], resnet["INT8 %"], resnet["INT8 drop pp"]) == ("99.0 ± 0.0", "97.5 ± 0.7", "1.5 ± 0.7")
    assert resnet["agree %"] == pytest.approx(98.5) and resnet["CPU ms FP32"] == pytest.approx(30.5)
    assert resnet["n"] == 2 and "vit_s16" not in table.index.get_level_values("backbone")  # failures: separate


def test_new_recipe_keys_missing_from_old_rows_count_as_default():
    import pandas as pd

    from eo_edge_zoo.analysis import hparams, varied
    rows = pd.DataFrame([dict(backbone="resnet50", init="imagenet_rgb", mode="ft", frac=0.1, seed=0,
                              config=json.dumps({"lr": 2e-4})),
                         dict(backbone="resnet50", init="imagenet_rgb", mode="ft", frac=0.1, seed=0,
                              config=json.dumps({"lr": 2e-4, "optimizer": "adam"}))])
    assert hparams(rows).optimizer.tolist() == ["adamw", "adam"] and varied(rows) == ["optimizer"]
