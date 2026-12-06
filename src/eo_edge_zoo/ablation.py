"""Recipe ablations: change one recipe setting at a time, starting from a base recipe per (backbone, init).

An ablation YAML (see configs/ablation.yaml) has the keys of a grid YAML (base, set, grid, rules), which define the
base runs, plus `factors`: {factor: {variant: {key: value}}}. Each variant is a base run with its overrides applied on
top. A value written as "x<k>" multiplies the base run's value, e.g. `lr: x0.5`. Variants identical to their base run
are dropped. Runs are launched with grid.launch_runs and analysed in notebooks/recipe_ablation.ipynb.
"""
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import yaml

from .config import RunConfig, config_hash, load_config
from .grid import GridSpec, Rule, Run, _override
from .results import read_results

BASE = "base"  # factor and variant name of the unchanged base runs
PAIR = ["backbone", "init"]
RELATIVE = re.compile(r"x(\d+(\.\d*)?|\.\d+)([eE]-?\d+)?")  # "x0.5", "x2", "x1e-1"
log = logging.getLogger(__name__)


@dataclass
class AblationRun(Run):
    factor: str = BASE
    variant: str = BASE

    def describe(self) -> str:
        return f"{super().describe()} | {self.factor}: {self.variant}"


def resolve(cfg: RunConfig, key: str, value: Any) -> Any:
    """`value`, or the base value times k when value is "x<k>" (epochs: the resolved max_epochs)."""
    if not (isinstance(value, str) and RELATIVE.fullmatch(value)):
        return value
    base_value = cfg.max_epochs if key == "epochs" else getattr(cfg, key)
    scaled = base_value * float(value[1:])
    return round(scaled) if isinstance(base_value, int) else scaled


@dataclass
class AblationSpec:
    grid: GridSpec
    factors: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str) -> "AblationSpec":
        with open(path) as file:
            spec = yaml.safe_load(file)
        factors = spec.pop("factors", None) or {}
        return cls(GridSpec.from_dict(spec, path), factors)

    def with_rules(self, rules: Sequence[Rule]) -> "AblationSpec":
        """Copy with `rules` appended to the base runs' rules (e.g. tuned.yaml's per-pair recipes)."""
        return AblationSpec(self.grid.with_rules(rules), self.factors)

    @property
    def changed_keys(self) -> list[str]:
        """Recipe keys some variant changes, in YAML order."""
        return list(dict.fromkeys(key for variants in self.factors.values() for changes in variants.values()
                                  for key in changes))

    def expand(self, overrides: Sequence[str] = ()) -> list[AblationRun]:
        """Base run, then one run per variant, for every base run of the grid.

        Override order (later wins): grid set/grid, rules, variant, `overrides`.
        """
        runs = []
        for grid_run in self.grid.expand():
            base_overrides = [*grid_run.overrides, *overrides]
            base_cfg = load_config(grid_run.base, base_overrides)
            base_hash = config_hash(base_cfg)
            runs.append(AblationRun(grid_run.base, base_overrides, base_cfg, base_hash))
            for factor, variants in self.factors.items():
                for variant, changes in variants.items():
                    variant_overrides = [*grid_run.overrides,
                                         *(_override(key, resolve(base_cfg, key, value)) for key, value in changes.items()),
                                         *overrides]
                    cfg = load_config(grid_run.base, variant_overrides)
                    run_id = config_hash(cfg)
                    if run_id == base_hash:
                        log.info("%s %s: %s equals the base recipe, skipped", base_cfg.backbone, factor, variant)
                        continue
                    runs.append(AblationRun(grid_run.base, variant_overrides, cfg, run_id, factor, variant))
        return runs


# --- analysis


def run_table(runs: Sequence[AblationRun], keys: Sequence[str] = ()) -> pd.DataFrame:
    """One row per run: config_hash, pair, seed, factor, variant, out_dir and the recipe values of `keys`."""
    rows = []
    for run in runs:
        cfg = run.cfg
        values = {key: (cfg.max_epochs if key == "epochs" else getattr(cfg, key)) for key in keys}
        rows.append(dict(config_hash=run.run_id, backbone=cfg.backbone, init=str(cfg.init), seed=cfg.seed,
                         factor=run.factor, variant=run.variant, out_dir=cfg.out_dir, results_csv=cfg.results_csv,
                         **{key: str(value) if hasattr(value, "value") else value for key, value in values.items()}))
    return pd.DataFrame(rows)


def results(runs: Sequence[AblationRun], keys: Sequence[str] = ()) -> pd.DataFrame:
    """run_table() joined with each run's results row (metrics NaN for runs not finished yet)."""
    table = run_table(runs, keys)
    rows = [read_results(path) for path in table.results_csv.unique()]
    rows = [frame for frame in rows if frame is not None]
    if not rows:
        return table
    metrics = pd.concat(rows).drop(columns=[*PAIR, "seed", "config"], errors="ignore")
    return table.merge(metrics.drop_duplicates("config_hash", keep="last"), on="config_hash", how="left")


def deltas(frame: pd.DataFrame, metric: str = "top1_test", scale: float = 100, relative: bool = False) -> pd.DataFrame:
    """Variant vs base run of the same pair and seed, then mean/std/n over seeds per (factor, variant, pair).

    Default: scale * (variant - base), e.g. pp for accuracy. relative=True: variant / base, e.g. for time or memory.
    `value` is the variant's own mean (times scale unless relative).
    """
    on = [*PAIR, "seed"]
    base = frame.loc[frame.factor == BASE, [*on, metric]]
    pairs = frame[frame.factor != BASE].merge(base, on=on, suffixes=("", "_base")).dropna(subset=[metric, f"{metric}_base"])
    pairs["delta"] = (pairs[metric] / pairs[f"{metric}_base"] if relative
                      else scale * (pairs[metric] - pairs[f"{metric}_base"]))
    pairs["value"] = pairs[metric] * (1 if relative else scale)
    return (pairs.groupby(["factor", "variant", *PAIR], sort=False)
                 .agg(mean=("delta", "mean"), std=("delta", "std"), n=("delta", "count"), value=("value", "mean"))
                 .reset_index())


def delta_table(frame: pd.DataFrame, factor: str | None = None, metric: str = "top1_test", scale: float = 100,
                relative: bool = False, decimals: int = 1) -> pd.DataFrame:
    """Wide "mean ± std" table of deltas(): rows (factor, variant), one column per pair; first row = base value."""
    d = deltas(frame, metric, scale, relative)
    if factor is not None:
        d = d[d.factor == factor]
    fmt = f"{{:.{decimals}f}} ± {{:.{decimals}f}}"
    d = d.assign(pair=d.backbone + " " + d.init, cell=[fmt.format(m, s if pd.notna(s) else 0)
                                                       for m, s in zip(d["mean"], d["std"], strict=True)])
    wide = d.pivot_table(index=["factor", "variant"], columns="pair", values="cell", aggfunc="first", sort=False)
    base = frame[frame.factor == BASE].assign(pair=lambda f: f.backbone + " " + f.init)
    base_values = base.groupby("pair")[metric].agg(["mean", "std"]) * (1 if relative else scale)
    base_row = pd.DataFrame([{pair: fmt.format(row["mean"], row["std"] if pd.notna(row["std"]) else 0)
                              for pair, row in base_values.iterrows()}],
                            index=pd.MultiIndex.from_tuples([(BASE, f"{metric} (absolute)")], names=["factor", "variant"]))
    return pd.concat([base_row, wide]).fillna("")


def read_curves(out_dir: str, run_id: str) -> pd.DataFrame | None:
    """The run's CSVLogger metrics (out_dir/runs/<hash>/metrics.csv), with the lr-* columns merged into `lr`
    (the largest group lr, i.e. the head's under layer decay). None if the run logged no curves."""
    path = os.path.join(out_dir, "runs", run_id, "metrics.csv")
    if not os.path.isfile(path):
        return None
    raw = pd.read_csv(path)
    lr_cols = [col for col in raw if col.startswith("lr-")]
    return raw.drop(columns=lr_cols).assign(lr=raw[lr_cols].max(axis=1) if lr_cols else float("nan"))


def curves(frame: pd.DataFrame, factor: str) -> pd.DataFrame:
    """Curves of the base runs and the `factor` variants, tagged with pair, seed and variant."""
    parts = []
    for row in frame[frame.factor.isin([BASE, factor])].itertuples():
        run_curves = read_curves(row.out_dir, row.config_hash)
        if run_curves is not None:
            parts.append(run_curves.assign(backbone=row.backbone, init=row.init, seed=row.seed, variant=row.variant))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# --- plots

PANEL_LABELS = {"lr": "learning rate", "train_loss": "train loss", "grad_norm": "grad norm (before clipping)",
                "val_top1": "val top-1", "train_acc": "train acc (augmented)", "weight_drift": "‖w − w0‖ / ‖w0‖",
                "weight_drift_1d": "drift of norm/bias params", "weight_drift_nd": "drift of weight matrices"}
SMOOTH = {"train_loss", "grad_norm"}  # noisy per-step series: rolling mean over logged points
LOG_Y = {"grad_norm"}


def _colours(variants: Sequence[str]) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    others = [variant for variant in variants if variant != BASE]
    return {BASE: "black", **dict(zip(others, plt.cm.tab10.colors, strict=False))}


def plot_overview(d: pd.DataFrame, xlabel: str = "Δ test top-1 vs base (pp)", reference: float = 0.0):
    """Dot plot of deltas(): one row per (factor, variant), one colour per pair, error bars = std over seeds."""
    import matplotlib.pyplot as plt

    rows = list(dict.fromkeys(zip(d.factor, d.variant, strict=True)))
    pairs = list(dict.fromkeys(d.backbone + " " + d.init))
    colour_of = dict(zip(pairs, plt.cm.tab10.colors, strict=False))
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows) + 1.5))
    offsets = {pair: (i - (len(pairs) - 1) / 2) * 0.22 for i, pair in enumerate(pairs)}
    y_of = {row: -i for i, row in enumerate(rows)}
    for item in d.itertuples():
        pair = f"{item.backbone} {item.init}"
        ax.errorbar(item.mean, y_of[(item.factor, item.variant)] + offsets[pair], xerr=item.std if pd.notna(item.std) else 0,
                    fmt="o", ms=5, color=colour_of[pair], capsize=2)
    ax.axvline(reference, color="gray", lw=1)
    previous = None
    for (factor, _), y in y_of.items():  # separator line at each new factor
        if factor != previous and previous is not None:
            ax.axhline(y + 0.5, color="lightgray", lw=0.8)
        previous = factor
    ax.set_yticks(list(y_of.values()), [f"{factor}: {variant}" for factor, variant in rows])
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(handles=[plt.Line2D([], [], color=c, marker="o", ls="", label=p) for p, c in colour_of.items()],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(pairs), frameon=False)
    fig.tight_layout()
    return fig


def plot_curves(c: pd.DataFrame, panels: Sequence[str] = ("lr", "train_loss", "val_top1"), title: str = "",
                smooth: int = 5):
    """Training curves, seed-mean per step: one row per panel (metric), one column per pair, one line per variant
    (base in black)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    if c.empty:
        log.warning("no curves to plot (runs not finished, or curves=false)")
        return None
    panels = [panel for panel in panels if panel in c]
    pairs = list(dict.fromkeys(c.backbone + " " + c.init))
    colour_of = _colours(list(dict.fromkeys(c.variant)))
    fig, axs = plt.subplots(len(panels), len(pairs), figsize=(4.6 * len(pairs), 2.7 * len(panels)),
                            sharex="col", squeeze=False)
    for col, pair in enumerate(pairs):
        pair_curves = c[(c.backbone + " " + c.init) == pair]
        for row, panel in enumerate(panels):
            ax = axs[row, col]
            for variant, colour in colour_of.items():
                series = (pair_curves[pair_curves.variant == variant].dropna(subset=[panel])
                          .groupby("step")[panel].mean())  # mean over seeds
                if series.empty:
                    continue
                if panel in SMOOTH:
                    series = series.rolling(smooth, min_periods=1, center=True).mean()
                style = dict(marker="o", ms=3) if panel.startswith(("val_", "train_acc", "weight_drift")) else {}
                ax.plot(series.index, series.values, color=colour, lw=2 if variant == BASE else 1.2,
                        label=variant, **style)
            if panel in LOG_Y:
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))  # "1.5", not "1.5x10^0"
                ax.yaxis.set_minor_formatter(StrMethodFormatter("{x:g}"))
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel(PANEL_LABELS.get(panel, panel))
            if row == 0:
                ax.set_title(pair)
        axs[-1, col].set_xlabel("step")
    handles = [plt.Line2D([], [], color=colour, lw=2, label=variant) for variant, colour in colour_of.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles), frameon=False,
               title=title or None)
    fig.tight_layout()
    return fig


def plot_sweep(frame: pd.DataFrame, factor: str, key: str, metric: str = "top1_test", log_x: bool = True,
               scale: float = 100):
    """`metric` (mean ± std over seeds) against the `key` value relative to the base run, one line per pair.
    For factors that vary one numeric key, like lr or weight decay."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter

    rows = frame[frame.factor.isin([BASE, factor])].dropna(subset=[metric])
    base_value = rows[rows.factor == BASE].groupby(PAIR)[key].first().rename("base_value")
    rows = rows.join(base_value, on=PAIR).assign(ratio=lambda f: f[key].astype(float) / f.base_value.astype(float))
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for (backbone, init), pair_rows in rows.groupby(PAIR, sort=False):
        stats = pair_rows.groupby("ratio")[metric].agg(["mean", "std"]) * scale
        ax.errorbar(stats.index, stats["mean"], yerr=stats["std"].fillna(0), marker="o", capsize=3,
                    label=f"{backbone} {init}")
    if log_x:
        ax.set_xscale("log")
    ratios = sorted(rows.ratio.dropna().unique())
    ax.set_xticks(ratios, [f"×{ratio:.3g}" for ratio in ratios])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.axvline(1, color="gray", lw=1, ls="--")
    ax.set_xlabel(f"{key} / base {key}")
    ax.set_ylabel(metric.replace("_", " ") + (" (%)" if scale == 100 else ""))
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig
