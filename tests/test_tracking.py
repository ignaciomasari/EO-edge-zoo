"""W&B mirror: offline runs (no network / login)."""
import sys

import pytest
from test_train import fake_eurosat

from eo_edge_zoo import tracking, train
from eo_edge_zoo.train import main

COMMON = ["frac=1.0", "seed=0", "img_size=32", "pretrained=false", "accelerator=cpu", "precision=32-true",
          "progress=false"]
FT = ["mode=ft", "backbone=resnet50", "init=s2_ssl", "epochs=2", "bs=8"]
LP = ["mode=lp", "backbone=resnet50", "init=s2_ssl", "lp_epochs=2", "lp_wd_grid=[0.0]"]


def capture_finished_run(monkeypatch) -> dict:
    """Record the live run's summary + config as tracking.finish closes it (offline runs keep only binary files)."""
    seen = {}
    real_finish = tracking.finish

    def spy(run, metrics):
        close = run.finish

        def capture(**kwargs):  # after tracking wrote the summary, before wandb closes the run
            seen.update(summary=dict(run.summary), config=dict(run.config))
            close(**kwargs)
        run.finish = capture
        real_finish(run, metrics)
    monkeypatch.setattr(tracking, "finish", spy)
    return seen


@pytest.mark.parametrize("mode_args", [FT, LP], ids=["ft", "lp"])
def test_run_mirrors_recipe_and_final_metrics_to_wandb(tmp_path, monkeypatch, mode_args):
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    seen = capture_finished_run(monkeypatch)
    row = main(["--set", *COMMON, *mode_args, "wandb=true", f"out_dir={tmp_path}"], data=fake_eurosat())
    summary, config = seen["summary"], seen["config"]
    assert summary["top1_test"] == pytest.approx(row["top1_test"]) and summary["n_train"] == 24
    assert config["config_hash"] == row["config_hash"] and config["backbone"] == "resnet50"
    if mode_args is FT:
        assert "train_loss" in summary  # curves streamed via Lightning logger, same run
    assert list((tmp_path / "wandb").glob("offline-run-*"))  # under out_dir, syncable later


def test_wandb_off_by_default_never_imports_it(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)  # any `import wandb` -> ImportError
    main(["--set", *COMMON, *FT, f"out_dir={tmp_path}"], data=fake_eurosat())
    assert not (tmp_path / "wandb").exists()


def test_crashed_run_closes_wandb_run_as_failed(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    finished = []
    monkeypatch.setattr(tracking, "finish", lambda run, metrics: (finished.append(metrics), run.finish(exit_code=1)))

    def boom(cfg, data):
        raise RuntimeError("cuda oom")
    monkeypatch.setitem(train.RUNNERS, train.Mode.FT, boom)
    with pytest.raises(RuntimeError, match="oom"):
        main(["--set", *COMMON, *FT, "wandb=true", f"out_dir={tmp_path}"], data=fake_eurosat())
    assert finished == [None] and not (tmp_path / "results.csv").exists()


def test_wandb_error_on_close_does_not_fail_logged_run(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    real_start = tracking.start

    def start_with_broken_close(cfg):
        run = real_start(cfg)
        close = run.finish

        def broken(**kwargs):
            close(**kwargs)
            raise ConnectionError("network down")
        run.finish = broken
        return run
    monkeypatch.setattr(tracking, "start", start_with_broken_close)
    row = main(["--set", *COMMON, *LP, "wandb=true", f"out_dir={tmp_path / 'new'}"], data=fake_eurosat())
    assert row["top1_test"] >= 0 and (tmp_path / "new" / "results.csv").exists()
    assert list((tmp_path / "new" / "wandb").glob("offline-run-*"))  # out_dir created before wandb.init
