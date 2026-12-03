"""Optional W&B mirror of a run.

results.csv stays the source of truth for resume and analysis; wandb is imported only when enabled.
"""
import dataclasses
import logging
import os
from typing import Any

from .config import RunConfig, config_hash, recipe
from .results import Metrics

log = logging.getLogger("eo_edge_zoo.tracking")


def start(cfg: RunConfig) -> Any:
    """Call wandb.init before training, so a missing login or package fails fast, not after GPU hours.

    The FT Lightning logger reuses this run.
    """
    import wandb

    os.makedirs(cfg.out_dir, exist_ok=True)  # wandb falls back to /tmp if dir is missing
    return wandb.init(project=cfg.wandb_project, name=config_hash(cfg), group=config_hash(cfg),  # group retries of a run
                      job_type=str(cfg.mode), dir=cfg.out_dir,
                      config={**recipe(cfg), "config_hash": config_hash(cfg)},
                      tags=[cfg.task, cfg.backbone, str(cfg.init), str(cfg.mode)])


def lightning_logger() -> Any:
    """Lightning logger that sends FT curves (train_loss, lr, val) to the run opened by start()."""
    from lightning.pytorch.loggers import WandbLogger

    return WandbLogger()


def finish(run: Any, metrics: Metrics | None) -> None:
    """Write final metrics to the run summary and close it; metrics=None marks the run failed (exit code 1).

    Never raises: a W&B error must not mask the training error or fail a run already in results.csv.
    """
    try:
        if metrics is not None:
            run.summary.update(dataclasses.asdict(metrics))
        run.finish(exit_code=0 if metrics is not None else 1)
    except Exception:
        log.exception("W&B finish failed (results.csv unaffected)")
