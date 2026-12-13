"""INT8 PTQ ablation: how much each part of the quantization recipe costs or recovers, per backbone.

The spec (configs/quant_ablation.yaml) names the checkpoints, a baseline QuantConfig and the values to try. Five
stages run on every checkpoint, each building on the configs the earlier ones selected:

1. factorial: every calibration (minmax, percentile clips, entropy) x every op set (all ops, compute ops only).
2. calib_n: the best factorial config of each backbone, with more calibration images.
3. exclude: the best config so far, with the k most damaged layers (lowest SQNR) kept in float.
4. leave_one_out: the final config of each backbone with one fix at a time set back to its baseline value.
5. calib_seed: the baseline and the final config with other draws of calibration images.

"Best" = highest mean val INT8 top-1 over the backbone's checkpoints (both inits, all seeds); the first candidate
wins ties, and candidates are ordered from the baseline outwards. Test is only reported, never used to choose.
`python -m eo_edge_zoo.quant_ablation --stage factorial` runs one stage. Resumable; a stage refuses to start until
every quantization of the stages before it has a row (ok or failed). Analysed in notebooks/quant_ablation.ipynb.
"""
import argparse
import logging
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import pandas as pd
import yaml

from . import quantize as q
from . import setup_logging
from .config import load_config, work_dir
from .quantize import QuantConfig

log = logging.getLogger("eo_edge_zoo.quant_ablation")  # not __name__: "__main__" under `python -m`
STAGES = ["factorial", "calib_n", "exclude", "leave_one_out", "calib_seed"]
SELECT = "top1_val_int8"  # selection metric (val); tables report top1_test_int8
FIXES = ["calib", "ops", "calib_n", "exclude_k"]  # in order of cost, the order of the ladder
FIX_LABELS = {"calib": "calibration", "ops": "op selection", "calib_n": "calibration images",
              "exclude_k": "layers kept in float"}
PAIR = ["backbone", "init"]


@dataclass
class QuantAblationSpec:
    ckpt_dir: str
    out: str
    onnx_dir: str
    baseline: QuantConfig
    calibs: list[str]
    ops: list[str]
    calib_n: list[int] = field(default_factory=list)
    exclude_k: list[int] = field(default_factory=list)
    calib_seeds: list[int] = field(default_factory=list)
    threads: int = 1
    latency_iters: int = 20
    device: str = "cpu"  # where ORT calibrates and scores (quantize.DEVICES)
    calib_batch: int = q.CALIB_BS

    @classmethod
    def load(cls, path: str) -> "QuantAblationSpec":
        """Reads the YAML; null paths default to the bake-off's <out_dir>/ckpt, quant_ablation.csv next to ckpt/ and
        onnx/ next to that (shared with quant.csv, so FP32 exports are reused). "{WORK_DIR}" is expanded."""
        with open(path) as file:
            raw = yaml.safe_load(file)
        expand = lambda value: value.replace("{WORK_DIR}", work_dir()) if isinstance(value, str) else value
        ckpt_dir = expand(raw.get("ckpt_dir")) or os.path.join(load_config().out_dir, "ckpt")
        out = expand(raw.get("out")) or os.path.join(os.path.dirname(os.path.abspath(ckpt_dir)), "quant_ablation.csv")
        onnx_dir = expand(raw.get("onnx_dir")) or os.path.join(os.path.dirname(os.path.abspath(out)), "onnx")
        base = dict(raw["baseline"])
        baseline = QuantConfig.from_calib(base.pop("calib"), **base)
        factorial = raw["factorial"]
        spec = cls(ckpt_dir, out, onnx_dir, baseline, list(factorial["calib"]), list(factorial["ops"]),
                   list(raw.get("calib_n") or []), list(raw.get("exclude_k") or []),
                   list(raw.get("calib_seeds") or []), raw.get("threads", 1), raw.get("latency_iters", 20),
                   raw.get("device", "cpu"), raw.get("calib_batch", q.CALIB_BS))
        if baseline.exclude_k or baseline not in spec.factorial_configs():
            raise ValueError(f"baseline {baseline.name} must be a factorial cell with exclude_k 0")
        return spec

    def factorial_configs(self) -> list[QuantConfig]:
        """Every calibration x op set at the baseline's calib_n and calib_seed, baseline values first."""
        calibs = sorted(self.calibs, key=lambda calib: calib != self.baseline.calib)
        ops = sorted(self.ops, key=lambda op_set: op_set != self.baseline.ops)
        return [QuantConfig.from_calib(calib, ops=op_set, calib_n=self.baseline.calib_n,
                                       calib_seed=self.baseline.calib_seed) for calib in calibs for op_set in ops]

    def checkpoints(self) -> list[str]:
        return q.checkpoints(self.ckpt_dir)


def _hash(path: str) -> str:
    return os.path.basename(path).removesuffix(".pt")


def read(spec: QuantAblationSpec) -> pd.DataFrame:
    """quant_ablation.csv rows (last per quantization), empty if nothing ran yet."""
    frame = q.read_quant(spec.out)
    return pd.DataFrame(columns=q.QUANT_COLS) if frame is None else frame


def pick(frame: pd.DataFrame, backbone: str, candidates: Sequence[QuantConfig]) -> QuantConfig:
    """The candidate with the highest mean val INT8 top-1 over the backbone's ok rows; the first one wins ties."""
    ok = frame[(frame.status == "ok") & (frame.backbone == backbone)]
    means = ok.groupby("quant_config")[SELECT].mean()
    scored = [(means.get(candidate.name, math.nan), -i, candidate) for i, candidate in enumerate(candidates)]
    scored = [entry for entry in scored if not math.isnan(entry[0])]
    if not scored:
        raise RuntimeError(f"no ok rows for {backbone} among {[c.name for c in candidates]}")
    return max(scored, key=lambda entry: entry[:2])[2]


@dataclass
class Selection:
    """Configs chosen for one backbone at each stage."""
    factorial: QuantConfig
    calib_n: QuantConfig
    final: QuantConfig


def revert(final: QuantConfig, baseline: QuantConfig, fix: str) -> QuantConfig:
    """final with one fix (FIXES) set back to its baseline value."""
    if fix == "calib":
        return replace(final, method=baseline.method, percentile=baseline.percentile)
    return replace(final, **{fix: getattr(baseline, fix)})


def ladder_configs(final: QuantConfig, baseline: QuantConfig) -> list[tuple[str, QuantConfig]]:
    """[(step, config)]: the baseline, then the fixes of final added one at a time in FIXES order."""
    steps, current = [("baseline", baseline)], baseline
    for fix in FIXES:
        current = (replace(current, method=final.method, percentile=final.percentile) if fix == "calib"
                   else replace(current, **{fix: getattr(final, fix)}))
        steps.append((f"+ {FIX_LABELS[fix]}", current))
    return steps


class Planner:
    """Jobs of each stage, from the spec and the rows written so far."""

    def __init__(self, spec: QuantAblationSpec, frame: pd.DataFrame | None = None):
        self.spec = spec
        self.frame = read(spec) if frame is None else frame
        self.ckpts = spec.checkpoints()

    def backbone_of(self) -> dict[str, str]:
        """Backbone of each checkpoint hash, from the factorial rows."""
        rows = self.frame.dropna(subset=["backbone"])
        return dict(zip(rows.config_hash, rows.backbone, strict=True))

    def backbones(self) -> list[str]:
        return sorted(set(self.backbone_of().values()))

    def _per_backbone(self, configs_of) -> list[tuple[str, QuantConfig]]:
        backbone_of = self.backbone_of()
        jobs = []
        for path in self.ckpts:
            backbone = backbone_of.get(_hash(path))
            if backbone is None:
                continue  # its factorial rows failed at load, so the checkpoint cannot be used
            jobs += [(path, qcfg) for qcfg in configs_of(backbone)]
        return jobs

    def _require(self, stage: str) -> None:
        """Raises unless every quantization of the stages before `stage` has a row."""
        have = set(zip(self.frame.config_hash, self.frame.quant_config, strict=True))
        for earlier in STAGES[:STAGES.index(stage)]:
            missing = [(_hash(path), qcfg.name) for path, qcfg in self.jobs(earlier, check=False)
                       if (_hash(path), qcfg.name) not in have]
            if missing:
                raise RuntimeError(f"stage {earlier!r} is not finished ({len(missing)} quantizations without a row, "
                                   f"e.g. {missing[0]}): run it before {stage!r}")

    def selection(self, backbone: str) -> Selection:
        spec = self.spec
        best = pick(self.frame, backbone, spec.factorial_configs())
        best_n = pick(self.frame, backbone, [best, *self.calib_n_configs(best)])
        final = pick(self.frame, backbone, [best_n, *self.exclude_configs(best_n)])
        return Selection(best, best_n, final)

    def calib_n_configs(self, best: QuantConfig) -> list[QuantConfig]:
        return [replace(best, calib_n=n) for n in self.spec.calib_n if n != best.calib_n]

    def exclude_configs(self, best: QuantConfig) -> list[QuantConfig]:
        return [replace(best, exclude_k=k) for k in self.spec.exclude_k if k]

    def leave_one_out_configs(self, final: QuantConfig) -> dict[str, QuantConfig]:
        """{fix: final with that fix reverted}, for the fixes where final differs from the baseline."""
        return {fix: revert(final, self.spec.baseline, fix) for fix in FIXES
                if revert(final, self.spec.baseline, fix) != final}

    def seed_configs(self, final: QuantConfig) -> list[QuantConfig]:
        return [replace(qcfg, calib_seed=seed) for qcfg in dict.fromkeys([self.spec.baseline, final])
                for seed in self.spec.calib_seeds if seed != qcfg.calib_seed]

    def jobs(self, stage: str, check: bool = True) -> list[tuple[str, QuantConfig]]:
        if stage not in STAGES:
            raise ValueError(f"stage {stage!r} not in {STAGES}")
        if stage == "factorial":
            return [(path, qcfg) for path in self.ckpts for qcfg in self.spec.factorial_configs()]
        if check:
            self._require(stage)
        if stage == "calib_n":
            return self._per_backbone(lambda bb: self.calib_n_configs(self.selection(bb).factorial))
        if stage == "exclude":
            return self._per_backbone(lambda bb: self.exclude_configs(self.selection(bb).calib_n))
        if stage == "leave_one_out":
            return self._per_backbone(lambda bb: list(self.leave_one_out_configs(self.selection(bb).final).values()))
        return self._per_backbone(lambda bb: self.seed_configs(self.selection(bb).final))

    def run(self, stage: str, dry_run: bool = False) -> pd.DataFrame | None:
        jobs = self.jobs(stage)
        if dry_run:
            done = set(zip(self.frame.config_hash[self.frame.status == "ok"],
                           self.frame.quant_config[self.frame.status == "ok"], strict=True))
            todo = [(path, qcfg) for path, qcfg in jobs if (_hash(path), qcfg.name) not in done]
            log.info("stage %s: %d quantizations, %d to do", stage, len(jobs), len(todo))
            return pd.DataFrame([dict(config_hash=_hash(path), quant_config=qcfg.name) for path, qcfg in todo])
        return q.quantize_jobs(jobs, self.spec.out, onnx_dir=self.spec.onnx_dir, threads=self.spec.threads,
                               latency_iters=self.spec.latency_iters, device=self.spec.device,
                               calib_batch=self.spec.calib_batch)


# --- analysis (test metric unless stated; selection used val only)


def _ok(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame.status == "ok"]


def _pair(frame: pd.DataFrame) -> pd.Series:
    return frame.backbone + " " + frame.init


def _fmt(mean: float, std: float, decimals: int = 1) -> str:
    return f"{mean:.{decimals}f} ± {0 if pd.isna(std) else std:.{decimals}f}"


def selection_table(planner: Planner) -> pd.DataFrame:
    """Per backbone: config chosen at each stage (by val) and its mean val INT8 top-1."""
    ok, rows = _ok(planner.frame), []
    for backbone in planner.backbones():
        chosen = planner.selection(backbone)
        for stage, qcfg in [("factorial", chosen.factorial), ("calib_n", chosen.calib_n), ("final", chosen.final)]:
            values = ok[(ok.backbone == backbone) & (ok.quant_config == qcfg.name)][SELECT]
            rows.append(dict(backbone=backbone, stage=stage, config=qcfg.name, val_int8=100 * values.mean()))
    return pd.DataFrame(rows).set_index(["backbone", "stage"]).round(2) if rows else pd.DataFrame()


def pair_best_table(planner: Planner) -> pd.DataFrame:
    """Per pair: the backbone's final config (chosen on both inits) next to the config that is best on val for this
    pair alone, with val and test INT8 top-1 of each and the gaps (pair best - backbone choice, in pp).

    Candidates are the configs run on every checkpoint of the pair with the baseline calibration draw (stage 5 draws
    are left out). Configs of stages 2-4 only exist for the backbone's own choices, so the pair best is the best of
    what ran, not of every possible config. A val gap that mostly disappears on test is selection noise; a gap that
    holds on test means the inits need different recipes.
    """
    ok, rows = _ok(planner.frame), []
    seed = planner.spec.baseline.calib_seed
    ok = ok[ok.calib_seed.isna() if seed is None else ok.calib_seed == seed]
    for (backbone, init), runs in ok.groupby(PAIR):
        by_config = runs.groupby("quant_config")
        n_ckpts = runs.config_hash.nunique()
        means = 100 * by_config[[SELECT, "top1_test_int8"]].mean()[by_config.config_hash.nunique() == n_ckpts]
        chosen = planner.selection(backbone).final.name
        if chosen not in means.index:
            continue
        # The backbone choice wins ties, so a pair best that differs from it is strictly better on val.
        best = chosen if means.loc[chosen, SELECT] >= means[SELECT].max() else means[SELECT].idxmax()
        (val, test), (best_val, best_test) = means.loc[chosen], means.loc[best]
        rows.append(dict(backbone=backbone, init=init, backbone_choice=chosen, val=val, test=test, pair_best=best,
                         pair_best_val=best_val, pair_best_test=best_test, val_gap_pp=best_val - val,
                         test_gap_pp=best_test - test, n=n_ckpts))
    return pd.DataFrame(rows).set_index(PAIR).round(2) if rows else pd.DataFrame()


def factorial_frame(planner: Planner, metric: str = "top1_test_int8") -> pd.DataFrame:
    """Mean and std over seeds of `metric` (in %) per pair x calibration x op set."""
    names = {qcfg.name: qcfg for qcfg in planner.spec.factorial_configs()}
    rows = _ok(planner.frame)
    rows = rows[rows.quant_config.isin(names)].assign(
        pair=_pair, calib=lambda f: f.quant_config.map(lambda name: names[name].calib),
        ops=lambda f: f.quant_config.map(lambda name: names[name].ops), value=lambda f: 100 * f[metric])
    return rows.groupby(["pair", "calib", "ops"], sort=False).value.agg(["mean", "std", "count"]).reset_index()


def factorial_table(planner: Planner, metric: str = "top1_test_int8") -> pd.DataFrame:
    """Wide "mean ± std" table: rows = calibration, columns = (pair, op set)."""
    d = factorial_frame(planner, metric)
    d["cell"] = [_fmt(m, s) for m, s in zip(d["mean"], d["std"], strict=True)]
    order = list(dict.fromkeys(qcfg.calib for qcfg in planner.spec.factorial_configs()))
    return d.pivot(index="calib", columns=["pair", "ops"], values="cell").reindex(order)


def main_effects(planner: Planner, metric: str = "top1_test_int8") -> pd.DataFrame:
    """Average effect (pp) of each factorial factor per pair: for calibration, each method minus the baseline method,
    averaged over op sets; for op sets, compute minus all, averaged over calibrations; interaction = how much the
    op-set effect changes between the baseline calibration and the best one (chosen on val, not on `metric`)."""
    d = factorial_frame(planner, metric).set_index(["pair", "calib", "ops"])["mean"].unstack("ops")
    val = factorial_frame(planner, SELECT).set_index(["pair", "calib", "ops"])["mean"].unstack("ops")
    base = planner.spec.baseline
    rows = []
    for pair, table in d.groupby(level="pair"):
        table = table.droplevel("pair")
        row = {"pair": pair}
        for calib in table.index:
            if calib != base.calib:
                row[f"calib {calib}"] = (table.loc[calib] - table.loc[base.calib]).mean()
        others = [op_set for op_set in table.columns if op_set != base.ops]
        for op_set in others:
            effect = table[op_set] - table[base.ops]
            row[f"ops {op_set}"] = effect.mean()
            row[f"ops {op_set} at {base.calib}"] = effect.loc[base.calib]
            row[f"ops {op_set} best calib"] = effect.loc[val.loc[pair][op_set].idxmax()]
        rows.append(row)
    return pd.DataFrame(rows).set_index("pair").round(1)


def _paired(frame: pd.DataFrame, a: str, b: str, metric: str = "top1_test_int8") -> pd.Series:
    """100 * (metric of config a - metric of config b), per checkpoint having both (ok)."""
    ok = _ok(frame).set_index(["config_hash", "quant_config"])[metric]
    if a == b:
        return 0 * ok.xs(a, level="quant_config").dropna()
    both = ok.unstack("quant_config").reindex(columns=[a, b]).dropna()
    return 100 * (both[a] - both[b])


def stage_deltas(planner: Planner, stage: str) -> pd.DataFrame:
    """calib_n or exclude stage: every config it tried minus the config it started from, in pp, paired per checkpoint,
    on val (what the selection saw) and test. Shows the tried variants even when the selection did not keep them."""
    if stage not in ("calib_n", "exclude"):
        raise ValueError("stage must be 'calib_n' or 'exclude'")
    ok, rows = _ok(planner.frame), []
    for backbone in planner.backbones():
        chosen = planner.selection(backbone)
        start = chosen.factorial if stage == "calib_n" else chosen.calib_n
        tried = planner.calib_n_configs(start) if stage == "calib_n" else planner.exclude_configs(start)
        for init, by_init in ok[ok.backbone == backbone].groupby("init"):
            for qcfg in tried:
                val = _paired(by_init, qcfg.name, start.name, SELECT)
                test = _paired(by_init, qcfg.name, start.name)
                rows.append(dict(backbone=backbone, init=init, start=start.name, variant=qcfg.name,
                                 kept=qcfg == (chosen.calib_n if stage == "calib_n" else chosen.final),
                                 **{"Δ val pp": _fmt(val.mean(), val.std(), 2) if len(val) else "",
                                    "Δ test pp": _fmt(test.mean(), test.std(), 2) if len(test) else ""}))
    return pd.DataFrame(rows).set_index(["backbone", "init", "variant"]) if rows else pd.DataFrame()


def ladder(planner: Planner, metric: str = "top1_test_int8") -> pd.DataFrame:
    """Per pair and ladder step: config, INT8 %, Δ vs previous step (pp, paired per checkpoint), drop vs FP32 (pp)
    and CPU ms. Steps that change nothing (the final config keeps that baseline value) show Δ 0."""
    ok, rows = _ok(planner.frame), []
    for backbone in planner.backbones():
        steps = ladder_configs(planner.selection(backbone).final, planner.spec.baseline)
        for init, by_init in ok[ok.backbone == backbone].groupby("init"):
            previous = None
            for step, qcfg in steps:
                runs = by_init[by_init.quant_config == qcfg.name]
                delta = (_paired(by_init, qcfg.name, previous.name, metric) if previous is not None
                         else pd.Series(dtype=float))
                rows.append(dict(backbone=backbone, init=init, step=step, config=qcfg.name,
                                 int8=100 * runs[metric].mean(), int8_std=100 * runs[metric].std(),
                                 delta=delta.mean(), delta_std=delta.std(),
                                 drop_pp=100 * (runs[metric.replace("int8", "fp32")] - runs[metric]).mean(),
                                 cpu_ms=runs.ort_int8_ms.mean(), n=len(runs)))
                previous = qcfg
    return pd.DataFrame(rows)


def ladder_table(planner: Planner, metric: str = "top1_test_int8") -> pd.DataFrame:
    d = ladder(planner, metric)
    d["INT8 %"] = [_fmt(m, s) for m, s in zip(d.int8, d.int8_std, strict=True)]
    d["Δ pp"] = ["" if pd.isna(m) else _fmt(m, s) for m, s in zip(d.delta, d.delta_std, strict=True)]
    return d.set_index(["backbone", "init", "step"])[["config", "INT8 %", "Δ pp", "drop_pp", "cpu_ms", "n"]].round(1)


def leave_one_out(planner: Planner, metric: str = "top1_test_int8") -> pd.DataFrame:
    """Per pair: final config minus final-with-one-fix-reverted (pp, paired), i.e. what the final recipe loses
    without that fix. Only fixes where final differs from the baseline."""
    ok, rows = _ok(planner.frame), []
    for backbone in planner.backbones():
        final = planner.selection(backbone).final
        for fix, reverted in planner.leave_one_out_configs(final).items():
            for init, by_init in ok[ok.backbone == backbone].groupby("init"):
                delta = _paired(by_init, final.name, reverted.name, metric)
                rows.append(dict(backbone=backbone, init=init, fix=FIX_LABELS[fix], without=reverted.name,
                                 cell=_fmt(delta.mean(), delta.std()) if len(delta) else "", n=len(delta)))
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    return d.assign(pair=_pair(d)).pivot(index="fix", columns="pair", values="cell").fillna("")


def seed_variance(planner: Planner, metric: str = "top1_test_int8") -> pd.DataFrame:
    """Per pair, for the baseline and the final config: mean INT8 %, std across calibration draws of one checkpoint
    and std across checkpoints for one draw, in pp. Each std is pooled (root of the mean variance), since averaging
    stds of 2-3 values is biased low. With exclude_k > 0, each draw also re-selects the layers kept in float."""
    ok, rows = _ok(planner.frame), []
    for backbone in planner.backbones():
        final = planner.selection(backbone).final
        for label, qcfg in [("baseline", planner.spec.baseline), ("final", final)]:
            seeds = [qcfg.calib_seed, *(s for s in planner.spec.calib_seeds if s != qcfg.calib_seed)]
            names = [replace(qcfg, calib_seed=seed).name for seed in seeds]
            runs = ok[(ok.backbone == backbone) & ok.quant_config.isin(names)]
            for init, by_init in runs.groupby("init"):
                values = 100 * by_init.pivot(index="config_hash", columns="quant_config", values=metric)
                rows.append(dict(backbone=backbone, init=init, config=label, name=qcfg.name,
                                 int8=values.stack().mean(), std_across_draws=values.var(axis=1).mean() ** 0.5,
                                 std_across_checkpoints=values.var(axis=0).mean() ** 0.5, draws=values.shape[1],
                                 checkpoints=values.shape[0]))
    return pd.DataFrame(rows).set_index(["backbone", "init", "config"]).round(2) if rows else pd.DataFrame()


def final_rows(planner: Planner) -> pd.DataFrame:
    """quant_ablation.csv rows of each backbone's final config (all checkpoints)."""
    finals = {backbone: planner.selection(backbone).final.name for backbone in planner.backbones()}
    frame = planner.frame
    return frame[frame.quant_config == frame.backbone.map(finals)]


def sqnr_profiles(planner: Planner) -> pd.DataFrame:
    """Per-tensor SQNR saved by the exclude stage (for the config it starts from, i.e. exclude_k=0), one row per
    checkpoint and tensor, with backbone, init and seed."""
    meta = planner.frame.drop_duplicates("config_hash").set_index("config_hash")[["backbone", "init", "seed"]]
    parts = []
    for backbone in planner.backbones():
        start = planner.selection(backbone).calib_n
        for config_hash, info in meta[meta.backbone == backbone].iterrows():
            path = os.path.join(planner.spec.onnx_dir, f"{config_hash}_int8_{start.name}_sqnr.csv")
            if os.path.isfile(path):
                parts.append(pd.read_csv(path).assign(config_hash=config_hash, config=start.name, **info.to_dict()))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# --- plots


def plot_factorial(planner: Planner, metric: str = "top1_test_int8"):
    """One heatmap per pair: calibration x op set, colour and label = mean INT8 % over seeds."""
    import matplotlib.pyplot as plt

    d = factorial_frame(planner, metric)
    pairs = list(dict.fromkeys(d.pair))
    order = list(dict.fromkeys(qcfg.calib for qcfg in planner.spec.factorial_configs()))
    ops = list(dict.fromkeys(qcfg.ops for qcfg in planner.spec.factorial_configs()))
    fig, axes = plt.subplots(1, len(pairs), figsize=(2.3 * len(pairs) + 1, 0.45 * len(order) + 1.6), squeeze=False)
    for ax, pair in zip(axes[0], pairs, strict=True):
        grid = d[d.pair == pair].pivot(index="calib", columns="ops", values="mean").reindex(index=order, columns=ops)
        image = ax.imshow(grid.values, vmin=0, vmax=100, cmap="viridis", aspect="auto")
        for (i, j), value in pd.DataFrame(grid.values).stack().items():
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=8,
                    color="black" if value > 60 else "white")
        ax.set_xticks(range(len(ops)), ops)
        ax.set_yticks(range(len(order)), order if ax is axes[0][0] else [])
        ax.set_title(pair.replace(" ", "\n"), fontsize=9)
    fig.colorbar(image, ax=axes[0].tolist(), label="INT8 test top-1 %", shrink=0.8)
    return fig


def plot_ladder(planner: Planner, metric: str = "top1_test_int8"):
    """INT8 % per ladder step, one line per pair (error bars = std over seeds), FP32 level as a dotted line."""
    import matplotlib.pyplot as plt

    d = ladder(planner, metric)
    fp32 = _ok(planner.frame).groupby(PAIR)[metric.replace("int8", "fp32")].mean() * 100
    steps = list(dict.fromkeys(d.step))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (pair, rows), colour in zip(d.groupby(PAIR, sort=False), plt.cm.tab10.colors, strict=False):
        x = [steps.index(step) for step in rows.step]
        ax.errorbar(x, rows.int8, yerr=rows.int8_std.fillna(0), marker="o", capsize=3, color=colour,
                    label=" ".join(pair))
        ax.axhline(fp32.get(pair, math.nan), color=colour, linestyle=":", linewidth=1)
    ax.set_xticks(range(len(steps)), steps, rotation=20, ha="right")
    ax.set_ylabel("INT8 test top-1 % (dotted: FP32)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_sqnr(profiles: pd.DataFrame, worst: int = 3):
    """SQNR per quantized tensor in graph order, one panel per pair, one line per seed; the `worst` lowest tensors of
    each line are labelled with the op types reading them."""
    import matplotlib.pyplot as plt

    pairs = list(dict.fromkeys(_pair(profiles)))
    fig, axes = plt.subplots(len(pairs), 1, figsize=(10, 2.4 * len(pairs)), squeeze=False)
    for ax, pair in zip(axes[:, 0], pairs, strict=True):
        rows = profiles[_pair(profiles) == pair]
        for seed, by_seed in rows.groupby("seed"):
            # inf = no quantization error at all (every value on the INT8 grid): not drawn
            by_seed = by_seed.sort_values("position").reset_index(drop=True).replace(math.inf, math.nan)
            ax.plot(by_seed.index, by_seed.sqnr_db, marker=".", markersize=3, linewidth=0.5, label=f"seed {seed}")
            ranked = by_seed.nsmallest(worst, "sqnr_db")
            for index, tensor in ranked.iterrows():
                ax.annotate(str(tensor.consumer_ops), (index, tensor.sqnr_db), fontsize=7)
        ax.set_title(f"{pair} ({rows.config.iloc[0]})", fontsize=9)
        ax.set_ylabel("SQNR dB")
        ax.legend(fontsize=7, loc="lower right")
    axes[-1, 0].set_xlabel("quantized activation tensor (graph order)")
    fig.tight_layout()
    return fig


def main(argv: Sequence[str] | None = None) -> Any:
    from .grid import REPO_ROOT

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", default=os.path.join(REPO_ROOT, "configs", "quant_ablation.yaml"))
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--dry-run", action="store_true", help="only list the quantizations still to do")
    args = parser.parse_args(argv)
    setup_logging()
    planner = Planner(QuantAblationSpec.load(args.spec))
    result = planner.run(args.stage, dry_run=args.dry_run)
    if args.dry_run:
        print(result.to_string() if len(result) else "nothing to do")
    return result


if __name__ == "__main__":
    main()
