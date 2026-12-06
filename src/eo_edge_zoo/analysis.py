"""Results analysis: hparams that vary (from each row's config JSON), seed-mean summary, paired deltas, Pareto.

"Notebook rows" are legacy rows logged without config/config_hash.
"""
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import pandas as pd

from .config import MODE_KEYS, OMIT_IF_DEFAULT, RECIPE_DEFAULTS
from .results import KEY

GROUP = [k for k in KEY if k != "seed"] + ["in_chans"]  # one summary row per group; seeds averaged
log = logging.getLogger(__name__)
BENCH_COLS = ["params_M", "infer_ips", "infer_mem_MB", "train_ips", "train_mem_MB"]  # bench.csv columns
EDGE_KEY = ["backbone", "in_chans", "img_size"]
QUANT_GROUP = ["backbone", "init", "frac", "in_chans", "img_size", "calib_method", "calib_n"]  # quant_table rows
EDGE_COLS = ["params_M", "macs_G", "act_mem_MB", "orin_fp16_est_ms", "orin_int8_est_ms", "ort_ms",
             "ort_p95_ms"]  # edge.csv metrics


def hparams(df: pd.DataFrame) -> pd.DataFrame:
    """Recipe values per row parsed from the `config` JSON (NaN for notebook rows). Run-key columns are dropped."""
    configs = [json.loads(config) if isinstance(config, str) else {} for config in df.config]
    recipe_values = pd.DataFrame(configs, index=df.index).drop(columns=KEY, errors="ignore")
    # Keys left out of the config at their default (and absent in older rows) mean the default, not "unknown".
    is_ft = df["mode"] == "ft" if "mode" in df else pd.Series(True, index=df.index)
    for key in OMIT_IF_DEFAULT & set(recipe_values.columns):
        default = RECIPE_DEFAULTS[key]
        recipe_values[key] = recipe_values[key].where(recipe_values[key].notna() | ~is_ft,
                                                      default.value if hasattr(default, "value") else default)
    return recipe_values.map(lambda value: json.dumps(value) if isinstance(value, (list, dict)) else value)  # hashable


def varied(df: pd.DataFrame) -> list[str]:
    """Recipe keys with >1 value within some (mode, frac) group; epochs resolved from frac thus don't count."""
    recipe_values = hparams(df)
    if recipe_values.empty:
        return []
    n_unique = recipe_values.groupby([df["mode"], df.frac]).nunique().max()
    return [k for k in recipe_values.columns if n_unique[k] > 1]


def with_varied(df: pd.DataFrame, split_by: Sequence[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Return (df plus split_by hparam columns, split_by).

    split_by=None uses varied(df); [] pools all recipes (e.g. lr tuned per backbone).
    """
    split_by = varied(df) if split_by is None else list(split_by)
    recipe_values = hparams(df)
    hparam_cols = [k for k in split_by if k in recipe_values]  # others (e.g. "recipe" from tag_by_grid) already in df
    return df.drop(columns=hparam_cols, errors="ignore").join(recipe_values[hparam_cols]), split_by


def tag_by_grid(df: pd.DataFrame, grids: Mapping[str, str]) -> pd.DataFrame:
    """Set recipe=name on rows whose config_hash is a run of grid `{name: grid.yaml}`.

    Rows in several grids are duplicated; rows in none (sweeps, --set variants, notebook rows) are dropped.
    """
    from .grid import expand  # lazy: grid imports models, hence torch

    parts = [df[df.config_hash.isin({run.run_id for run in expand(grid_path)})].assign(recipe=name)
             for name, grid_path in grids.items()]
    return pd.concat(parts, ignore_index=True)


def summary(df: pd.DataFrame, bench: pd.DataFrame | None = None,
            split_by: Sequence[str] | None = None, edge: pd.DataFrame | None = None) -> pd.DataFrame:
    """Mean ± std of top1_test over seeds per run key + split_by keys.

    Optionally merges `bench` throughput and `edge` metrics; edge rows match on each row's img_size (from config),
    and edge params_M wins over bench's.
    """
    df, split_by = with_varied(df, split_by)
    group = GROUP + split_by
    if edge is not None and "img_size" not in group:
        df = df.drop(columns="img_size", errors="ignore").join(hparams(df).reindex(columns=["img_size"]))
        group.append("img_size")
    agg = (df.groupby(group, dropna=False)
             .agg(top1=("top1_test", "mean"), std=("top1_test", "std"), n=("seed", "count"),
                  ft_mem_MB=("train_peak_mem_MB", "max"), ft_time_s=("train_time_s", "mean"))
             .reset_index())
    if bench is not None:
        agg = agg.merge(bench, on=["backbone", "in_chans"], how="left")
    if edge is not None:
        agg = agg.drop(columns=[col for col in edge if col in agg and col not in EDGE_KEY])
        as_float = lambda frame: frame.assign(img_size=frame.img_size.astype(float))  # match keys incl. NaN
        agg = as_float(agg).merge(as_float(edge), on=EDGE_KEY, how="left")
    return agg


def _delta(rows_a: pd.DataFrame, rows_b: pd.DataFrame, on: list[str], extra: Iterable[str] = ()) -> pd.DataFrame:
    """Seed-paired 100·(a − b) of top1_test, aggregated to mean/std/n per `on` keys (minus seed) and `extra`."""
    pairs = rows_a.merge(rows_b, on=on, suffixes=("_a", "_b"))  # pandas matches NaN keys to NaN (notebook rows)
    pairs["delta"] = 100 * (pairs.top1_test_a - pairs.top1_test_b)
    group = [k for k in on if k != "seed"] + list(extra)
    return pairs.groupby(group, dropna=False).delta.agg(mean="mean", std="std", n="count").reset_index()


def paired_delta(df: pd.DataFrame, key: str, value_a: Any, value_b: Any,
                 split_by: Sequence[str] | None = None) -> pd.DataFrame:
    """pp delta of rows with key==value_a minus key==value_b, paired on all other keys.

    Pairing on frac and seed means both sides trained on the same label subset.
    """
    if split_by is not None and key not in df:  # key is an hparam, so its column must be added
        split_by = [*split_by, key]
    df, split_by = with_varied(df, split_by)
    on = [k for k in [*KEY, *split_by] if k != key]
    rows_with = lambda value: df.loc[df[key] == value, on + ["top1_test"]]
    return _delta(rows_with(value_a), rows_with(value_b), on)


def ft_lp_gap(df: pd.DataFrame, split_by: Sequence[str] | None = None) -> pd.DataFrame:
    """pp gap FT − LP per seed; each FT recipe vs each LP recipe (shared split keys must match)."""
    df, split_by = with_varied(df, split_by)
    mode_only = set().union(*MODE_KEYS.values())
    on = [k for k in KEY if k != "mode"] + [k for k in split_by if k not in mode_only]  # keys of both modes, plus tags
    own_keys = {mode: [k for k in split_by if k in MODE_KEYS[mode]] for mode in MODE_KEYS}
    rows_of = lambda mode: df.loc[df["mode"] == mode, on + own_keys[mode] + ["top1_test"]]
    return _delta(rows_of("ft"), rows_of("lp"), on, extra=own_keys["ft"] + own_keys["lp"])


def table(agg: pd.DataFrame, split_by: Sequence[str] = ()) -> pd.DataFrame:
    """Wide table: rows (backbone, init, *split_by), columns like "FT 10%" holding "mean ± std" (%).

    Bench / edge columns are appended if merged into agg.
    """
    agg = agg.assign(**{k: agg[k].astype(object).where(agg[k].notna(), "–") for k in split_by})  # NaN: other mode's key
    std = agg["std"].fillna(0)
    cell = (100 * agg.top1).map("{:.1f}".format) + " ± " + (100 * std).map("{:.1f}".format)
    column = agg["mode"].str.upper() + " " + (100 * agg.frac).map("{:g}%".format)
    index_cols = ["backbone", "init", *split_by]
    wide = (agg.assign(cell=cell, column=column)
               .pivot_table(index=index_cols, columns="column", values="cell", aggfunc="first").fillna(""))
    for cols, decimals in ((BENCH_COLS, 0), ([col for col in EDGE_COLS if col not in BENCH_COLS], 2)):
        if cols := [col for col in cols if col in agg]:
            wide = wide.join(agg.groupby(index_cols, dropna=False)[cols].first().round(decimals))
    return wide


def quant_table(quant: pd.DataFrame) -> pd.DataFrame:
    """Summarise quant.csv rows with status "ok", one row per QUANT_GROUP.

    Columns: FP32 / INT8 test top-1 and INT8 drop as "mean ± std" over seeds (drop paired per seed),
    FP32-vs-INT8 prediction agreement, model size, CPU latency, n seeds.
    """
    ok_rows = quant[quant.status == "ok"]
    groups = ok_rows.groupby(QUANT_GROUP, dropna=False)
    mean_std = lambda values, scale: f"{scale * values.mean():.1f} ± {scale * values.std(ddof=1) if len(values) > 1 else 0:.1f}"
    fmt = lambda col, scale: groups[col].agg(mean_std, scale=scale)
    return pd.DataFrame({
        "FP32 %": fmt("top1_test_fp32", 100), "INT8 %": fmt("top1_test_int8", 100),
        "INT8 drop pp": fmt("int8_drop_pp", 1),
        "agree %": 100 * groups.int8_agree.mean(), "MB FP32": groups.fp32_MB.mean(), "MB INT8": groups.int8_MB.mean(),
        "CPU ms FP32": groups.ort_fp32_ms.mean(), "CPU ms INT8": groups.ort_int8_ms.mean(), "n": groups.size()})


def pareto(points: pd.DataFrame, x: str = "infer_ips", y: str = "top1", maximize_x: bool = True) -> pd.DataFrame:
    """Points no other point beats on both x and y, sorted by x. Higher y is better; higher x too unless
    maximize_x=False."""
    keep, best = [], float("-inf")
    ordered = points.dropna(subset=[x, y]).sort_values([x, y], ascending=[not maximize_x, False])
    for i, point in ordered.iterrows():
        if point[y] > best:
            keep.append(i)
            best = point[y]
    return points.loc[keep].sort_values(x)


def variants(agg: pd.DataFrame, split_by: list[str]) -> list[tuple[str, pd.DataFrame]]:
    """[(title, rows)], one per combination of split_by values seen in FT rows.

    NaN (a key that belongs to the other mode) matches every combination.
    """
    if not split_by:
        return [("", agg)]
    ft_rows = agg[agg["mode"] == "ft"] if (agg["mode"] == "ft").any() else agg
    out = []
    for combo in ft_rows[split_by].drop_duplicates().itertuples(index=False):
        mask = pd.Series(True, index=agg.index)
        for key, value in zip(split_by, combo, strict=True):
            if pd.notna(value):
                mask &= agg[key].isna() | (agg[key] == value)
        title = ", ".join(f"{key}={value}" for key, value in zip(split_by, combo, strict=True) if pd.notna(value))
        out.append((title, agg[mask]))
    return out


def plot_pareto(agg: pd.DataFrame, split_by: Sequence[str] = (), x: str = "infer_ips",
                xlabel: str = "inference img/s", ylabel: str = "test top-1 (%)", maximize_x: bool = True):
    """Accuracy vs `x` scatter with FT Pareto frontier: subplot rows = split_by combinations, columns = label fraction.

    Marker encoding is explained in the markdown of notebooks/eurosat_bakeoff.ipynb. Pass maximize_x=False when x is
    latency or MACs.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import NullFormatter, StrMethodFormatter

    colour_of = dict(zip(sorted(agg.backbone.unique()), plt.cm.tab10.colors, strict=False))  # palette > backbones
    marker_of = dict(zip(sorted(agg.init.unique()), "s^DvPX", strict=False))  # "o" reserved for FT/LP legend
    fracs, groups = sorted(agg.frac.unique()), variants(agg, list(split_by))
    fig, axs = plt.subplots(len(groups), len(fracs), figsize=(5.5 * len(fracs), 4.5 * len(groups)),
                            sharex=True, squeeze=False)
    if agg[x].isna().any():
        log.warning("no %s value (skipped): %s", x,
                    agg.loc[agg[x].isna(), ["backbone", "in_chans"]].drop_duplicates().values.tolist())
    for ax_row, (title, rows) in zip(axs, groups, strict=True):
        for ax, frac in zip(ax_row, fracs, strict=True):
            points = rows[(rows.frac == frac) & rows[x].notna()]
            for _, point in points.iterrows():
                colour = colour_of[point.backbone]
                ax.errorbar(point[x], 100 * point.top1, yerr=100 * (point["std"] if pd.notna(point["std"]) else 0),
                            fmt=marker_of[point.init], ms=8, color=colour,
                            mfc=colour if point["mode"] == "ft" else "none", capsize=3)
            frontier = pareto(points[points["mode"] == "ft"], x, maximize_x=maximize_x)
            if len(frontier):
                ax.plot(frontier[x], 100 * frontier.top1, "k--", lw=1, zorder=0)
            ax.set_xscale("log")
            ax.grid(alpha=0.3)
            lo, hi = points[x].min(), points[x].max()
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))  # plain ticks "1, 2, 3 ms", not "10^0, 2x10^0"
            ax.xaxis.set_minor_formatter(StrMethodFormatter("{x:g}") if hi < 10 * lo else NullFormatter())
            ax.set_xlabel(xlabel)
            ax.set_title(f"{100 * frac:g}% labels" + (f" | {title}" if title else ""))
        ax_row[0].set_ylabel(ylabel)
    handles = [Patch(color=colour, label=backbone) for backbone, colour in colour_of.items()] + \
        [Line2D([], [], color="gray", marker=marker, ls="", label=init) for init, marker in marker_of.items()] + \
        [Line2D([], [], color="gray", marker="o", ls="", label="FT"),
         Line2D([], [], color="gray", marker="o", mfc="none", ls="", label="LP")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return fig
