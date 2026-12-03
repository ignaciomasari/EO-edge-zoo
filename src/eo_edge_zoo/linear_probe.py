"""Linear probe: a linear head trained on cached pooled features of a frozen backbone. Plain torch.

The head's weight decay is chosen from cfg.lp_wd_grid on val.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import models
from .config import RunConfig
from .data import EVAL_BS, Data, batch_indices, train_subset
from .results import LPMetrics
from .tasks import Task, get_task


def device_of(cfg: RunConfig) -> torch.device:
    want_gpu = cfg.accelerator in ("auto", "gpu", "cuda")
    return torch.device("cuda" if want_gpu and torch.cuda.is_available() else "cpu")


def features_path(cfg: RunConfig) -> str:
    """Feature cache path. Defaults (224px, pretrained, bf16) keep the notebook's file name; others add a suffix."""
    tag = "" if cfg.img_size == 224 else f"_{cfg.img_size}px"
    tag += "" if cfg.pretrained else "_rand"
    tag += "" if cfg.precision.startswith("bf16") else "_fp32"
    return os.path.join(cfg.out_dir, f"feats_{cfg.backbone}_{cfg.init}{tag}.pt")


@torch.inference_mode()
def extract_features(cfg: RunConfig, data: Data, device: torch.device) -> dict[str, torch.Tensor]:
    """Return {split: float features [N, D]} from the frozen backbone in eval mode, no aug. Cached in out_dir."""
    path = features_path(cfg)
    if os.path.isfile(path):
        return torch.load(path)
    model, spec = models.build_from(cfg, data["train"][0], num_classes=0, device=device)  # 0: timm returns pooled features
    model.eval()
    use_bf16 = device.type == "cuda" and cfg.precision.startswith("bf16")
    feats = {}
    for split, (x, y) in data.items():
        batch_feats = []
        for batch_idx in batch_indices(len(y), EVAL_BS, False):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                batch_feats.append(model(models.preprocess(x[batch_idx], spec, False, cfg.img_size)).float().cpu())
        feats[split] = torch.cat(batch_feats)
    os.makedirs(cfg.out_dir, exist_ok=True)
    torch.save(feats, path)
    return feats


def train_linear(feats: torch.Tensor, y: torch.Tensor, wd: float, cfg: RunConfig) -> nn.Linear:
    torch.manual_seed(cfg.seed)
    head = nn.Linear(feats.size(1), cfg.num_classes).to(feats.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.lp_lr, weight_decay=wd)
    batch_size = min(cfg.lp_bs, len(y))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, cfg.lp_epochs * math.ceil(len(y) / batch_size))
    for _ in range(cfg.lp_epochs):
        for batch_idx in batch_indices(len(y), batch_size, True):
            loss = F.cross_entropy(head(feats[batch_idx]), y[batch_idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
    return head


@torch.no_grad()
def _score(task: Task, head: nn.Module, feats: torch.Tensor, y: torch.Tensor) -> float:
    return task.score(head(feats).argmax(1), y)


def run_lp(cfg: RunConfig, data: Data) -> LPMetrics:
    """Standardise features with train-subset stats, pick the best wd on val, and report that head on test."""
    device, task = device_of(cfg), get_task(cfg.task)
    feats = extract_features(cfg, data, device)
    train_idx, _, y_train = train_subset(data, cfg)
    train_feats, y_train = feats["train"][train_idx].to(device), y_train.to(device)
    mean, std = train_feats.mean(0), train_feats.std(0) + 1e-6
    standardised = lambda split: ((feats[split].to(device) - mean) / std, data[split][1].to(device))
    train_feats = (train_feats - mean) / std
    (val_feats, y_val), (test_feats, y_test) = standardised("val"), standardised("test")
    heads = [(wd, train_linear(train_feats, y_train, wd, cfg)) for wd in cfg.lp_wd_grid]
    val_score, wd, head = max(((_score(task, head, val_feats, y_val), wd, head) for wd, head in heads),
                            key=lambda candidate: candidate[0])
    return LPMetrics(n_train=len(train_idx), top1_val=val_score, top1_test=_score(task, head, test_feats, y_test), lp_wd=wd)
