from pathlib import Path

import pytest

from eo_edge_zoo.config import config_hash, load_config


def write(tmp_path, text):
    yaml_path = tmp_path / "c.yaml"
    yaml_path.write_text(text)
    return str(yaml_path)


def test_yaml_values_loaded(tmp_path):
    cfg = load_config(write(tmp_path, "backbone: vit_s16\ninit: s2_ssl\nlr: 1.0e-4\n"))
    assert (cfg.backbone, cfg.init, cfg.lr) == ("vit_s16", "s2_ssl", 1e-4)


def test_overrides_win_and_are_typed(tmp_path):
    cfg = load_config(write(tmp_path, "frac: 0.1\nseed: 0\n"), ["frac=0.01", "seed=2", "pretrained=false"])
    assert cfg.frac == 0.01 and cfg.seed == 2 and cfg.pretrained is False


def test_unknown_key_raises(tmp_path):
    with pytest.raises(ValueError, match="lrr"):
        load_config(write(tmp_path, "lrr: 1\n"))
    with pytest.raises(ValueError, match="sed"):
        load_config(None, ["sed=1"])


def test_epochs_default_from_fraction_table():
    # notebook recipe: 1% -> 200, 10% -> 50, 100% -> 15
    assert [load_config(None, [f"frac={f}"]).max_epochs for f in (0.01, 0.1, 1.0)] == [200, 50, 15]
    assert load_config(None, ["frac=0.1", "epochs=3"]).max_epochs == 3


def test_repo_default_yaml_matches_notebook_recipe():
    cfg = load_config(str(Path(__file__).parents[1] / "configs" / "default.yaml"))
    assert (cfg.lr, cfg.wd, cfg.warmup_frac, cfg.label_smooth, cfg.clip, cfg.bs, cfg.img_size) == \
        (2e-4, 0.05, 0.05, 0.1, 1.0, 64, 224)


# --- config hash (resume / grid identity)


def test_hash_ignores_key_order_and_system_fields(tmp_path):
    config_a = load_config(write(tmp_path, "lr: 1.0e-4\nseed: 1\n"))
    config_b = load_config(None, ["seed=1", "lr=1.0e-4", "num_workers=4", "progress=false",
                           f"out_dir={tmp_path}", "accelerator=cpu", "wandb=true", "wandb_project=other"])
    assert config_hash(config_a) == config_hash(config_b)


@pytest.mark.parametrize("change", ["lr=1.0e-3", "drop_path_rate=0.1", "aug=none", "seed=1", "mode=lp"])
def test_hash_changes_with_recipe(change):
    assert config_hash(load_config(None, [change])) != config_hash(load_config())


@pytest.mark.parametrize("bad", ["aug=flip", "mode=kd"])
def test_invalid_choice_raises(bad):
    with pytest.raises(ValueError, match=bad.split("=")[1]):
        load_config(None, [bad])


def test_hash_ignores_fields_of_other_mode():
    lp = lambda *o: config_hash(load_config(None, ["mode=lp", *o]))
    ft = lambda *o: config_hash(load_config(None, ["mode=ft", *o]))
    assert lp("lr=1.0e-3", "drop_path_rate=0.1") == lp()
    assert lp("lp_lr=1.0e-2") != lp()
    assert ft("lp_epochs=5") == ft()


def test_numbers_coerced_to_field_types():
    # YAML reads "1e-3" (no dot) as str
    cfg = load_config(None, ["lr=1e-3", "lp_lr=5e-4", "bs=32", "drop_path_rate=0"])
    assert (cfg.lr, cfg.lp_lr, cfg.bs, cfg.drop_path_rate) == (1e-3, 5e-4, 32, 0.0)
    assert isinstance(cfg.drop_path_rate, float)
    assert config_hash(cfg) == config_hash(load_config(None, ["lr=1.0e-3", "lp_lr=5.0e-4", "bs=32"]))


def test_hash_uses_resolved_epochs():
    base = config_hash(load_config(None, ["frac=0.1"]))
    assert config_hash(load_config(None, ["frac=0.1", "epochs_by_frac={0.01: 1, 0.1: 50, 1.0: 1}"])) == base
    assert config_hash(load_config(None, ["frac=0.1", "epochs=50"])) == base
    assert config_hash(load_config(None, ["frac=0.1", "epochs=51"])) != base


def test_work_dir_placeholder_in_paths():
    from eo_edge_zoo.config import work_dir
    cfg = load_config(None, ["out_dir={WORK_DIR}/x"])
    assert cfg.out_dir == f"{work_dir()}/x" and cfg.results_csv == f"{work_dir()}/x/results.csv"


def test_work_dir_env_overrides_default(monkeypatch, tmp_path):
    monkeypatch.setenv("EO_EDGE_ZOO_WORK_DIR", str(tmp_path))
    cfg = load_config(None, ["data_root={WORK_DIR}/d"])
    assert cfg.data_root == f"{tmp_path}/d" and cfg.out_dir == f"{tmp_path}/saved_models/eo_edge_zoo/eurosat"


def test_text_overrides_tolerate_quotes_and_spaces():
    cfg = load_config(None, ["mode= lp", "init='s2_ssl'", "precision=16", "data_root=null"])
    assert (cfg.mode, cfg.init, cfg.precision) == ("lp", "s2_ssl", "16") and cfg.data_root.endswith("eurosat")


# --- refactor guards: finished runs keep their ids
def test_hash_pinned_to_existing_results():
    # aeaffa0489 = run 84/108 of the real bake-off log
    assert config_hash(load_config()) == "c244a4f977"
    assert config_hash(load_config(None, ["mode=lp"])) == "6bb3c95df5"
    assert config_hash(load_config(None, ["backbone=vit_s16", "init=s2_ssl", "frac=0.01", "seed=2"])) == "aeaffa0489"


def test_invalid_init_raises():
    with pytest.raises(ValueError, match="s2_sl"):
        load_config(None, ["init=s2_sl"])


def test_direct_construction_validated_and_coerced():
    from eo_edge_zoo.config import Init, Mode, RunConfig
    cfg = RunConfig(mode="lp", init="s2_ssl", lr="1e-3", out_dir="{WORK_DIR}/x")
    assert cfg.mode is Mode.LP and cfg.init is Init.S2_SSL and cfg.lr == 1e-3 and "{" not in cfg.results_csv
    with pytest.raises(ValueError, match="kd"):
        RunConfig(mode="kd")


# --- task
def test_task_defaults_to_eurosat_and_sets_head_size():
    cfg = load_config()
    assert cfg.task == "eurosat" and cfg.num_classes == 10
    assert load_config(None, ["num_classes=7"]).num_classes == 7  # explicit override kept


def test_unknown_task_raises():
    with pytest.raises(ValueError, match="eurosa"):
        load_config(None, ["task=eurosa"])


def test_eurosat_hash_omits_task_other_tasks_include_it(monkeypatch):
    # eurosat: hash identical to pre-task bake-off runs (see test_hash_pinned_to_existing_results)
    from test_tasks import other_order_task

    from eo_edge_zoo.config import recipe
    from eo_edge_zoo.tasks import TASKS
    assert "task" not in recipe(load_config())
    monkeypatch.setitem(TASKS, "file_order", other_order_task())
    other = load_config(None, ["task=file_order"])
    assert recipe(other)["task"] == "file_order" and other.num_classes == 3
    assert config_hash(other) != config_hash(load_config())


# --- recipe keys added after the bake-off: default values must not change existing hashes


def test_hashes_of_existing_runs_unchanged_by_new_recipe_keys():
    # Values recorded before optimizer / wd_filter / layer_decay / sched existed.
    assert config_hash(load_config()) == "c244a4f977"
    assert config_hash(load_config(None, ["mode=lp"])) == "6bb3c95df5"
    assert config_hash(load_config(None, ["backbone=vit_s16", "lr=5e-4", "frac=0.01", "seed=2"])) == "74aa4da913"
    assert config_hash(load_config(None, ["optimizer=adamw", "sched=cosine", "wd_filter=true", "layer_decay=1",
                                          "diagnostics=true"])) == "c244a4f977"


@pytest.mark.parametrize("change", ["optimizer=adam", "sched=linear", "wd_filter=false", "layer_decay=0.75"])
def test_new_recipe_keys_change_hash_when_not_default(change):
    assert config_hash(load_config(None, [change])) != config_hash(load_config())


@pytest.mark.parametrize("bad", ["optimizer=lion", "sched=step"])
def test_invalid_optimizer_or_schedule_raises(bad):
    with pytest.raises(ValueError, match=bad.split("=")[1]):
        load_config(None, [bad])
