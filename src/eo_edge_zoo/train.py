"""Train and evaluate one run (FT via Lightning, or LP) and log its results row.

`python -m eo_edge_zoo.train --set mode=lp backbone=vit_s16 seed=1`
"""
import argparse
import dataclasses
import logging
import math
import time
import warnings
from collections.abc import Callable, Sequence
from functools import partial, partialmethod
from typing import Any

import lightning as L
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from . import models, setup_logging, tracking
from .checkpoint import save_checkpoint
from .config import Aug, Mode, Optimizer, RunConfig, Sched, config_hash, load_config
from .data import EVAL_BS, Data, train_subset
from .linear_probe import run_lp
from .results import FTMetrics, Metrics, ResultRow, log_row
from .tasks import Task, get_task

log = logging.getLogger("eo_edge_zoo.train")  # not __name__, which is "__main__" under `python -m`
# Data is in-RAM int16 tensors and preprocessing runs on GPU, so loader workers would not help.
warnings.filterwarnings("ignore", ".*does not have many workers.*")


def lr_lambda(step: int, warmup_steps: int, total: int, sched: Sched = Sched.COSINE) -> float:
    """LR multiplier: linear warmup over `warmup_steps` steps, then `sched` (cosine or linear decay to 0 at step
    `total`, or constant)."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total - warmup_steps)
    if sched == Sched.CONSTANT:
        return 1.0
    if sched == Sched.LINEAR:
        return max(0.0, 1 - progress)
    return 0.5 * (1 + math.cos(math.pi * progress))


NO_DECAY_NAMES = ("*.bias", "*pos_embed", "*cls_token")  # plus every 1-d param (norm weights, layer scale)


def param_groups(model: nn.Module, wd: float, wd_filter: bool = True, layer_decay: float = 1.0) -> list[dict[str, Any]]:
    """Optimizer param groups with weight decay `wd`.

    wd_filter: no weight decay on norm/bias (1-d) params, pos_embed and cls_token.
    layer_decay < 1: timm's layer-wise groups, each with an "lr_scale" of layer_decay^(depth below the head).
    """
    if layer_decay < 1:
        from timm.optim import param_groups_layer_decay
        return param_groups_layer_decay(model, weight_decay=wd, layer_decay=layer_decay,
                                        no_weight_decay_list=NO_DECAY_NAMES if wd_filter else (),
                                        weight_decay_exclude_1d=wd_filter)
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        skip = wd_filter and (param.ndim <= 1 or name.endswith((".bias", "pos_embed", "cls_token")))
        (no_decay if skip else decay).append(param)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def make_optimizer(model: nn.Module, cfg: RunConfig) -> torch.optim.Optimizer:
    """cfg.optimizer over param_groups(); each group's lr is cfg.lr times its layer-decay lr_scale."""
    groups = param_groups(model, cfg.wd, cfg.wd_filter, cfg.layer_decay)
    for group in groups:
        group["lr"] = cfg.lr * group.get("lr_scale", 1.0)
    if cfg.optimizer is Optimizer.SGD:
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=0.9, nesterov=True)
    optimizer_class = torch.optim.Adam if cfg.optimizer is Optimizer.ADAM else torch.optim.AdamW
    return optimizer_class(groups, lr=cfg.lr)


def _norm(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    """L2 norm of all tensors taken together, in fp32."""
    return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(t.float()) for t in tensors]))


class FTModule(L.LightningModule):
    """Full fine-tune. Preprocessing and D4 aug run on GPU after batch transfer; eval metrics come from the task."""

    def __init__(self, model: nn.Module, spec: models.InputSpec, cfg: RunConfig, total_steps: int, task: Task):
        super().__init__()
        self.model, self.spec, self.cfg, self.total_steps, self.task = model, spec, cfg, total_steps, task
        self.criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smooth)
        self.last_loss, self.train_time_s = float("nan"), float("nan")

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def on_train_start(self):  # time only the train loop, not setup/teardown (same as eurosat_bakeoff.ipynb)
        if self.cfg.diagnostics:  # starting weights, to log how far training moves them
            self.init_params = {name: param.detach().clone() for name, param in self.model.named_parameters()}
        self._sync()
        self._start_time = time.perf_counter()

    def on_train_end(self):
        self._sync()
        self.train_time_s = time.perf_counter() - self._start_time

    def forward(self, x):
        return self.model(x)

    def on_after_batch_transfer(self, batch, dataloader_idx):
        x, y = batch
        self.spec.to(self.device)
        aug = self.trainer.training and self.cfg.aug is Aug.D4
        return models.preprocess(x, self.spec, aug, self.cfg.img_size), y

    def training_step(self, batch, _):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        self.last_loss = loss.detach()
        self.log("train_loss", loss, on_step=True, on_epoch=False, prog_bar=True)
        if self.cfg.diagnostics:  # on augmented batches, as the model sees them
            self.log("train_acc", (logits.argmax(1) == y).float().mean(), on_step=False, on_epoch=True)
        return loss

    def on_before_optimizer_step(self, optimizer):
        """Diagnostics: gradient norm before clipping (Lightning clips after this hook)."""
        if self.cfg.diagnostics and self.global_step % self.trainer.log_every_n_steps == 0:
            grads = [param.grad for param in self.model.parameters() if param.grad is not None]
            self.log("grad_norm", _norm(grads), on_step=True, on_epoch=False)

    def on_train_epoch_end(self):
        """Diagnostics: weight drift ||w - w0|| / ||w0||, overall and split into 1-d (norm/bias) and other params."""
        if not self.cfg.diagnostics:
            return
        params = dict(self.model.named_parameters())
        for suffix, names in (("", list(params)), ("_1d", [n for n in params if params[n].ndim <= 1]),
                              ("_nd", [n for n in params if params[n].ndim > 1])):
            if names:
                moved = _norm([params[n].detach() - self.init_params[n] for n in names])
                self.log(f"weight_drift{suffix}", moved / _norm([self.init_params[n] for n in names]))

    def _eval_start(self):
        self.preds, self.targets = [], []

    def _eval_step(self, batch):
        x, y = batch
        self.preds.append(self(x).argmax(1))
        self.targets.append(y)

    def _eval_end(self, split):
        empty = torch.empty(0, dtype=torch.long, device=self.device)
        metrics = self.task.metrics(torch.cat(self.preds or [empty]), torch.cat(self.targets or [empty]))
        for name, value in metrics.items():
            self.log(f"{split}_{name}", value)

    on_validation_epoch_start = on_test_epoch_start = _eval_start
    on_validation_epoch_end = partialmethod(_eval_end, "val")
    on_test_epoch_end = partialmethod(_eval_end, "test")

    def validation_step(self, batch, _):
        self._eval_step(batch)

    def test_step(self, batch, _):
        self._eval_step(batch)

    def configure_optimizers(self):
        cfg = self.cfg
        optimizer = make_optimizer(self.model, cfg)
        warmup_steps = max(1, int(cfg.warmup_frac * self.total_steps))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, partial(lr_lambda, warmup_steps=warmup_steps, total=self.total_steps, sched=cfg.sched))
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def _loader(x: torch.Tensor, y: torch.Tensor, batch_size: int, train: bool, num_workers: int = 0) -> DataLoader:
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=train,
                      drop_last=train and len(y) >= batch_size,
                      num_workers=num_workers, persistent_workers=num_workers > 0,
                      pin_memory=torch.cuda.is_available())


def _loggers(cfg: RunConfig) -> list | bool:
    """FT curve loggers (per-step train_loss and lr; val acc if val_every; diagnostics) for out_dir/{runs,tb}/<hash> and/or W&B."""
    loggers = []
    if cfg.curves:
        from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
        run_id = config_hash(cfg)
        loggers.append(CSVLogger(cfg.out_dir, name="runs", version=run_id))
        if cfg.tensorboard:
            loggers.append(TensorBoardLogger(cfg.out_dir, name="tb", version=run_id))
    if cfg.wandb:
        loggers.append(tracking.lightning_logger())
    return loggers or False


def run_ft(cfg: RunConfig, data: Data) -> FTMetrics:
    torch.backends.cudnn.benchmark = True  # faster but not bit-exact; same as eurosat_bakeoff.ipynb
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    model, spec = models.build_from(cfg, data["train"][0])
    _, x, y = train_subset(data, cfg)
    steps_per_epoch = max(1, len(y) // cfg.bs)
    module = FTModule(model, spec, cfg, steps_per_epoch * cfg.max_epochs, get_task(cfg.task))
    loggers = _loggers(cfg)
    trainer = L.Trainer(accelerator=cfg.accelerator, devices=1, precision=cfg.precision, max_epochs=cfg.max_epochs,
                        gradient_clip_val=cfg.clip, logger=loggers, enable_checkpointing=False,
                        callbacks=[L.pytorch.callbacks.LearningRateMonitor("step")] if loggers else None,
                        log_every_n_steps=min(10, steps_per_epoch), check_val_every_n_epoch=max(1, cfg.val_every),
                        enable_progress_bar=cfg.progress, enable_model_summary=False, num_sanity_val_steps=0)
    on_cuda = trainer.strategy.root_device.type == "cuda"
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
    val_loader = _loader(*data["val"], EVAL_BS, False, cfg.num_workers) if cfg.val_every > 0 else None
    trainer.fit(module, _loader(x, y, cfg.bs, True, cfg.num_workers), val_loader)
    peak_mem_mb = torch.cuda.max_memory_allocated() / 2**20 if on_cuda else float("nan")

    def score(split: str, evaluate: Callable) -> float:  # evaluate: trainer.validate or trainer.test
        loader = _loader(*data[split], EVAL_BS, False, cfg.num_workers)
        return evaluate(module, loader, verbose=False)[0][f"{split}_{module.task.primary_metric}"]
    metrics = FTMetrics(n_train=len(y), top1_val=score("val", trainer.validate), top1_test=score("test", trainer.test),
                        steps=trainer.global_step, final_loss=float(module.last_loss),
                        train_time_s=module.train_time_s, train_peak_mem_MB=peak_mem_mb)
    if cfg.save_ckpt:
        log.info("checkpoint -> %s", save_checkpoint(cfg, module.model, module.spec, metrics))
    return metrics


RUNNERS: dict[Mode, Callable[[RunConfig, Data], Metrics]] = {Mode.FT: run_ft, Mode.LP: run_lp}


def run(cfg: RunConfig, data: Data | None = None) -> ResultRow:
    """Run one config and append its results row to cfg.results_csv.

    data: {split: (x int16, y)}; loaded via task.load() when None.
    """
    L.seed_everything(cfg.seed, workers=True, verbose=False)
    if cfg.save_ckpt and cfg.mode is Mode.LP:
        log.warning("save_ckpt ignored for LP (no fine-tuned weights)")
    wandb_run = tracking.start(cfg) if cfg.wandb else None
    logged = None  # set only once the row is in results.csv (source of truth); W&B then marks the run ok
    try:
        data = data or get_task(cfg.task).load(cfg.data_root)
        metrics = RUNNERS[cfg.mode](cfg, data)
        row = ResultRow.from_run(cfg, metrics)
        log_row(cfg.results_csv, row)
        logged = metrics
    finally:
        if wandb_run is not None:
            tracking.finish(wandb_run, logged)
    return row


def main(argv: Sequence[str] | None = None, data: Data | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="YAML (default: built-in defaults, same as configs/default.yaml)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="config overrides")
    args = parser.parse_args(argv)
    setup_logging()
    row = dataclasses.asdict(run(load_config(args.config, args.set), data))
    print({key: (round(value, 4) if isinstance(value, float) else value) for key, value in row.items()
           if key != "config"})
    return row


if __name__ == "__main__":
    main()
