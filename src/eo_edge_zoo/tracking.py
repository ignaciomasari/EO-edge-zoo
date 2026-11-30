"""Optional W&B mirror of a run. results.csv stays source of truth (resume, analysis); wandb imported only if enabled."""
import dataclasses
import logging
import os
from typing import Any

from .config import RunConfig, config_hash, recipe
from .results import Metrics

log = logging.getLogger("eo_edge_zoo.tracking")


def start(cfg: RunConfig) -> Any:
    """wandb.init before training: missing login / package fails fast, not after GPU hours. FT logger reuses it."""
    import wandb

    os.makedirs(cfg.out_dir, exist_ok=True)  # else wandb may fall back to /tmp
    return wandb.init(project=cfg.wandb_project, name=config_hash(cfg), group=config_hash(cfg),  # group: retries
                      job_type=str(cfg.mode), dir=cfg.out_dir,
                      config={**recipe(cfg), "config_hash": config_hash(cfg)},
                      tags=[cfg.task, cfg.backbone, str(cfg.init), str(cfg.mode)])


def lightning_logger() -> Any:
    """FT curves (train_loss, lr, val) -> active run from start()."""
    from lightning.pytorch.loggers import WandbLogger

    return WandbLogger()


def finish(run: Any, metrics: Metrics | None) -> None:
    """Final metrics -> run summary; None = run failed / not in results.csv (exit code 1).
    Never raises: a W&B error must not mask the training error or fail a run already in results.csv."""
    try:
        if metrics is not None:
            run.summary.update(dataclasses.asdict(metrics))
        run.finish(exit_code=0 if metrics is not None else 1)
    except Exception:
        log.exception("W&B finish failed (results.csv unaffected)")
