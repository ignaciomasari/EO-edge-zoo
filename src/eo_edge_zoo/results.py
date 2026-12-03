"""Append-only results CSV with a fixed schema.

LP and FT rows share one header; columns that do not apply to a mode are NaN.
"""
import dataclasses
import json
import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .config import RunConfig, config_hash, recipe
from .tasks import get_task

NAN = math.nan
log = logging.getLogger(__name__)


@dataclass(kw_only=True)
class Metrics:
    """Runner output common to LP and FT."""
    n_train: int
    top1_val: float
    top1_test: float


@dataclass(kw_only=True)
class LPMetrics(Metrics):
    lp_wd: float  # weight decay picked on val


@dataclass(kw_only=True)
class FTMetrics(Metrics):
    steps: int
    final_loss: float
    train_time_s: float
    train_peak_mem_MB: float  # NaN when not trained on GPU


@dataclass(kw_only=True)
class ResultRow:
    """One CSV row. Field order is the CSV header: never reorder, or existing files get moved to .bak."""
    backbone: str
    init: str
    mode: str
    frac: float
    seed: int
    in_chans: int
    n_train: int
    top1_val: float
    top1_test: float
    lp_wd: float = NAN              # LP only
    steps: float = NAN              # FT only; float so LP rows can hold NaN
    final_loss: float = NAN
    train_time_s: float = NAN
    train_peak_mem_MB: float = NAN
    config_hash: str                # recipe id (hash of `config`)
    config: str                     # recipe JSON

    @classmethod
    def from_run(cls, cfg: RunConfig, metrics: Metrics) -> "ResultRow":
        return cls(backbone=cfg.backbone, init=str(cfg.init), mode=str(cfg.mode), frac=cfg.frac, seed=cfg.seed,
                   in_chans=get_task(cfg.task).in_chans(cfg.init), **dataclasses.asdict(metrics),
                   config_hash=config_hash(cfg), config=json.dumps(recipe(cfg), sort_keys=True))


RESULT_COLS = [result_field.name for result_field in dataclasses.fields(ResultRow)]
KEY = RESULT_COLS[:5]  # backbone, init, mode, frac, seed


def _ensure_schema(path: str) -> bool:
    """True if `path` exists with header RESULT_COLS. A file with another (old/corrupt) header is moved to .bak."""
    if not os.path.isfile(path):
        return False
    with open(path) as file:
        header = file.readline().strip().split(",")
    if header != RESULT_COLS:
        os.replace(path, path + ".bak")
        log.warning("schema mismatch: moved to %s.bak", path)
        return False
    return True


def read_results(path: str) -> pd.DataFrame | None:
    """Results as a DataFrame, or None if the file is missing or was moved to .bak.

    Re-runs (same config_hash, e.g. to save a checkpoint) keep only the last row. Rows without a hash
    (legacy rows logged directly by the notebook) are all kept.
    """
    if not _ensure_schema(path):
        return None
    df = pd.read_csv(path, dtype={"config_hash": str})  # else all-digit hashes parse as int and lose leading zeros
    rerun = df.config_hash.notna() & df.config_hash.duplicated(keep="last")
    return df[~rerun].reset_index(drop=True)


def log_row(path: str, row: ResultRow | Mapping[str, Any]) -> None:
    """Append one row; a partial mapping is fine (missing columns become NaN). A file with another header is moved
    to .bak first."""
    if isinstance(row, ResultRow):
        row = dataclasses.asdict(row)
    if unknown := set(row) - set(RESULT_COLS):
        raise ValueError(f"unknown result cols: {sorted(unknown)}")
    _ensure_schema(path)
    append_csv(path, pd.DataFrame([row]).reindex(columns=RESULT_COLS))


def append_csv(path: str, df: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df.to_csv(path, mode="a", header=not os.path.isfile(path), index=False)


def done_keys(path: str) -> set[tuple]:
    df = read_results(path)
    if df is None:
        return set()
    return set(map(tuple, df[KEY].astype({"frac": float, "seed": int}).values.tolist()))


def done_hashes(path: str) -> set[str]:
    """config_hash of finished runs; legacy notebook rows without a hash are ignored."""
    df = read_results(path)
    return set() if df is None else set(df.config_hash.dropna())
