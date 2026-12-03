"""Task-agnostic data helpers: split types, stratified label-fraction subsets, index batching, band statistics."""
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from .config import RunConfig

Split = tuple[torch.Tensor, torch.Tensor]  # (x: int16 [N,C,H,W] in task.bands order, y: long [N])
Data = dict[str, Split]                   # split name ("train" | "val" | "test") -> Split
EVAL_BS = 256  # batch size for evaluation and linear-probe feature extraction


def subset_idx(y: np.ndarray | torch.Tensor, frac: float, seed: int, num_classes: int) -> np.ndarray:
    """Sorted indices of a stratified subset keeping `frac` of each class.

    Depends only on (y, frac, seed), so every model trains on the same images and runs can be compared seed-paired.
    """
    y = y.numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
    if frac >= 1.0:
        return np.arange(len(y))
    rng = np.random.default_rng(10_000 + seed)
    per_class = [rng.choice(np.flatnonzero(y == label), max(1, round(frac * (y == label).sum())), replace=False)
                 for label in range(num_classes)]
    return np.sort(np.concatenate(per_class))


def train_subset(data: Data, cfg: "RunConfig") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (idx, x, y) of the stratified train subset for cfg.frac (label fraction) and cfg.seed."""
    idx = torch.from_numpy(subset_idx(data["train"][1], cfg.frac, cfg.seed, cfg.num_classes))
    return idx, data["train"][0][idx], data["train"][1][idx]


def band_stats(x: torch.Tensor, max_samples: int = 2000) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-band mean/std of raw DN over the first max_samples images; z-scores imagenet_13ch input."""
    x_float = x[:max_samples].float()
    return x_float.mean((0, 2, 3)), x_float.std((0, 2, 3))


def batch_indices(num_samples: int, batch_size: int, shuffle: bool, drop_last: bool = False) -> Iterator[torch.Tensor]:
    """Yield index batches. drop_last is ignored when there is less than one full batch, so tiny subsets still train."""
    order = torch.randperm(num_samples) if shuffle else torch.arange(num_samples)
    stop = num_samples - num_samples % batch_size if (drop_last and num_samples >= batch_size) else num_samples
    for start in range(0, stop, batch_size):
        yield order[start:start + batch_size]
