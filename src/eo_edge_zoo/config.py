"""Run config: a YAML file plus `key=value` overrides, parsed into a RunConfig.

Unknown keys and invalid enum choices raise instead of being silently ignored.
"""
import dataclasses
import hashlib
import json
import os
import types
import typing
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import yaml

POD_WORK_DIR = "/home/jovyan/work"


def work_dir() -> str:
    """$EO_EDGE_ZOO_WORK_DIR, else the pod PVC if present, else the parent dir.

    Same rule as notebooks/eurosat_bakeoff.ipynb. Read on every call so tests can patch the env.
    """
    return os.environ.get("EO_EDGE_ZOO_WORK_DIR") or (POD_WORK_DIR if os.path.isdir(POD_WORK_DIR) else "..")


DEFAULT_TASK = "eurosat"  # left out of recipe() so hashes match runs from before `task` existed
EPOCHS_BY_FRAC = {0.01: 200, 0.1: 50, 1.0: 15}  # same per fraction for every backbone


# StrEnum compares, hashes, JSON-encodes and formats like plain str, so config_hash and CSVs stay unchanged.
class Mode(StrEnum):
    FT = "ft"  # full fine-tune (Lightning)
    LP = "lp"  # frozen features + linear head


class Init(StrEnum):
    IMAGENET_RGB = "imagenet_rgb"    # ImageNet weights, RGB bands
    IMAGENET_13CH = "imagenet_13ch"  # ImageNet weights, stem tiled to 13 bands
    S2_SSL = "s2_ssl"                # SSL4EO-S12 MoCo weights, 13 bands

    @property
    def in_chans(self) -> int:
        return 3 if self is Init.IMAGENET_RGB else 13


class Aug(StrEnum):
    D4 = "d4"  # random flips + transpose
    NONE = "none"


class Optimizer(StrEnum):
    ADAMW = "adamw"  # decoupled weight decay
    ADAM = "adam"    # weight decay added to the gradient (L2), as in torch.optim.Adam
    SGD = "sgd"      # momentum 0.9, Nesterov; weight decay as L2


class Sched(StrEnum):
    """LR shape after warmup."""
    COSINE = "cosine"      # cosine decay to 0
    LINEAR = "linear"      # linear decay to 0
    CONSTANT = "constant"  # flat at lr


@dataclass
class RunConfig:
    # run
    task: str = DEFAULT_TASK  # key in tasks.TASKS
    mode: Mode = Mode.FT
    backbone: str = "resnet50"
    init: Init = Init.IMAGENET_RGB
    frac: float = 0.1  # fraction of the train split used (label budget)
    seed: int = 0
    # shared
    img_size: int = 224
    num_classes: int | None = None  # None: use the task's
    pretrained: bool = True
    precision: str = "bf16-mixed"
    # FT recipe
    epochs: int | None = None  # None: use epochs_by_frac[frac]
    epochs_by_frac: dict[float, int] = field(default_factory=lambda: dict(EPOCHS_BY_FRAC))
    optimizer: Optimizer = Optimizer.ADAMW
    lr: float = 2e-4
    wd: float = 0.05
    wd_filter: bool = True       # no weight decay on norm/bias (1-d) params, pos_embed and cls_token
    layer_decay: float = 1.0     # <1: layer-wise LR decay, lr * layer_decay^(depth below the head); 1 = off
    warmup_frac: float = 0.05    # share of total steps spent in LR warmup
    sched: Sched = Sched.COSINE
    label_smooth: float = 0.1
    clip: float = 1.0            # gradient-norm clip
    bs: int = 64
    drop_rate: float = 0.0       # head dropout (timm)
    drop_path_rate: float = 0.0  # stochastic depth, linear over blocks (timm)
    aug: Aug = Aug.D4
    val_every: int = 0           # >0: log a val accuracy curve every n epochs
    # LP recipe
    lp_epochs: int = 100
    lp_lr: float = 1e-3
    lp_bs: int = 256
    lp_wd_grid: list[float] = field(default_factory=lambda: [0.0, 1e-4, 1e-3, 1e-2])
    # system (not in hash)
    out_dir: str | None = None      # None: WORK_DIR/saved_models/eo_edge_zoo/<task>
    data_root: str | None = None    # None: WORK_DIR/data/<task>
    results_csv: str | None = None  # None: out_dir/results.csv (same file as the notebook)
    accelerator: str = "auto"
    num_workers: int = 0            # DataLoader workers; 0 is fine since data is already in RAM
    progress: bool = True
    diagnostics: bool = False       # FT: also log gradient norm, weight drift from init and train accuracy
    curves: bool = True             # FT: write out_dir/runs/<hash>/metrics.csv
    tensorboard: bool = False       # FT: also write TensorBoard events (needs tensorboard)
    save_ckpt: bool = False         # FT: save weights to out_dir/ckpt/<hash>.pt (~100 MB for RN50)
    wandb: bool = False             # mirror run to W&B (needs wandb; results.csv stays source of truth)
    wandb_project: str = "eo-edge-zoo"

    def __post_init__(self):
        """Coerce types (YAML parses "1e-3" as str), validate enum choices, resolve paths. Idempotent."""
        for config_field in dataclasses.fields(self):
            value, field_type = getattr(self, config_field.name), base_type(config_field.type)
            if value is None:
                continue
            if isinstance(field_type, type) and issubclass(field_type, StrEnum):
                try:
                    value = field_type(value)
                except ValueError:
                    raise ValueError(f"{config_field.name}={value!r} not in {[str(m) for m in field_type]}") from None
            elif field_type in (int, float):
                value = field_type(value)
            setattr(self, config_field.name, value)
        self.epochs_by_frac = {float(frac): int(epochs) for frac, epochs in self.epochs_by_frac.items()}
        self.lp_wd_grid = [float(wd) for wd in self.lp_wd_grid]
        from .tasks import get_task  # lazy: tasks imports config (Init), avoid a cycle
        task = get_task(self.task)
        if self.num_classes is None:
            self.num_classes = task.num_classes
        root = work_dir()
        self.out_dir = self.out_dir or os.path.join(root, "saved_models", "eo_edge_zoo", self.task)
        self.data_root = self.data_root or os.path.join(root, "data", self.task)
        self.results_csv = self.results_csv or os.path.join(self.out_dir, "results.csv")
        for key in ("out_dir", "data_root", "results_csv"):  # expand "{WORK_DIR}/..." placeholders
            setattr(self, key, getattr(self, key).replace("{WORK_DIR}", root))

    @property
    def max_epochs(self) -> int:
        return self.epochs if self.epochs is not None else self.epochs_by_frac[self.frac]


def base_type(annotation: Any) -> Any:
    """`int | None` -> `int`; other annotations are returned unchanged."""
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        return next(arg for arg in typing.get_args(annotation) if arg is not type(None))
    return annotation


SHARED_KEYS = {"task", "mode", "backbone", "init", "frac", "seed", "img_size", "num_classes", "pretrained", "precision"}
SYSTEM_KEYS = {"out_dir", "data_root", "results_csv", "accelerator", "num_workers", "progress", "curves", "tensorboard",
               "save_ckpt", "wandb", "wandb_project", "diagnostics"}
FT_KEYS = {"epochs", "epochs_by_frac", "lr", "wd", "warmup_frac", "label_smooth", "clip", "bs",
           "drop_rate", "drop_path_rate", "aug", "val_every", "optimizer", "wd_filter", "layer_decay", "sched"}
# Recipe keys added after the bake-off ran. They are left out of the hash while at their default,
# so runs from before they existed keep their hash and are not redone.
OMIT_IF_DEFAULT = {"optimizer", "wd_filter", "layer_decay", "sched"}
LP_KEYS = {"lp_epochs", "lp_lr", "lp_bs", "lp_wd_grid"}
MODE_KEYS = {Mode.FT: FT_KEYS, Mode.LP: LP_KEYS}
# Every field must be in exactly one group; otherwise a new field silently changes (or misses) the hash.
_key_groups = (SHARED_KEYS, SYSTEM_KEYS, FT_KEYS, LP_KEYS)
assert set().union(*_key_groups) == {field.name for field in dataclasses.fields(RunConfig)} and \
    sum(map(len, _key_groups)) == len(dataclasses.fields(RunConfig))


RECIPE_DEFAULTS = {field.name: field.default for field in dataclasses.fields(RunConfig)
                   if field.default is not dataclasses.MISSING}


def recipe(cfg: RunConfig) -> dict[str, Any]:
    """Fields that define the run for cfg.mode (shared keys plus the mode's own), with epochs resolved."""
    keep = SHARED_KEYS | MODE_KEYS[cfg.mode]
    values = {key: value for key, value in dataclasses.asdict(cfg).items() if key in keep}
    if cfg.task == DEFAULT_TASK:
        del values["task"]
    for key in OMIT_IF_DEFAULT & values.keys():
        if values[key] == RECIPE_DEFAULTS[key]:
            del values[key]
    if cfg.mode == Mode.FT:
        del values["epochs_by_frac"]
        values["epochs"] = cfg.max_epochs
    return values


def config_hash(cfg: RunConfig) -> str:
    """Run id: short sha1 of recipe(), so it covers backbone, init, frac and seed too."""
    return hashlib.sha1(json.dumps(recipe(cfg), sort_keys=True).encode()).hexdigest()[:10]


def load_config(path: str | None = None, overrides: Sequence[str] = ()) -> RunConfig:
    """Load optional YAML, then apply ["key=value", ...] overrides.

    Override values are parsed as YAML; text fields fall back to the raw string.
    """
    values = {}
    if path:
        with open(path) as file:
            values.update(yaml.safe_load(file) or {})
    fields = dataclasses.fields(RunConfig)
    str_keys = {field.name for field in fields
                if isinstance(base_type(field.type), type) and issubclass(base_type(field.type), str)}
    for override in overrides:
        key, _, raw = override.partition("=")
        key = key.strip()
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError:
            value = raw
        if key in str_keys and not isinstance(value, (str, type(None))):  # YAML: "{WORK_DIR}/x" is a dict, "16" an int
            value = raw.strip()
        values[key] = value
    if unknown := set(values) - {field.name for field in fields}:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return RunConfig(**values)
