"""Grid launcher: one subprocess per run; finished runs (config_hash in results) are skipped, failures logged.

`python -m eo_edge_zoo.grid configs/grid.yaml [--set epochs=2] [--dry-run]`
grid.yaml: base (config path, relative to the grid file), set (fixed overrides), grid (key -> list; cartesian product),
rules (optional [{when: {backbone: .., init: ..}, set: {..}}]: extra overrides for matching runs, e.g. tuned recipes).
"""
import argparse
import itertools
import json
import logging
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

import pandas as pd
import yaml

from . import setup_logging
from .checkpoint import ckpt_path
from .config import RunConfig, config_hash, load_config
from .models import available
from .results import KEY, append_csv, done_hashes

SRC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # src/, put on the children's PYTHONPATH
REPO_ROOT = os.path.dirname(SRC_ROOT)  # configs/ live here
TRAIN_CMD = [sys.executable, "-m", "eo_edge_zoo.train"]
log = logging.getLogger("eo_edge_zoo.grid")  # not __name__, which is "__main__" under `python -m`


@dataclass
class Run:
    base: str
    overrides: list[str]  # ["key=value", ...] passed to child as --set
    cfg: RunConfig
    run_id: str  # config_hash

    def describe(self) -> str:
        cfg = self.cfg
        return f"{cfg.mode} {cfg.backbone} {cfg.init} frac={cfg.frac} seed={cfg.seed}"


def to_plain(value: Any) -> Any:
    """Unwrap an Enum to its value so yaml.safe_dump accepts it."""
    return value.value if isinstance(value, Enum) else value


def _override(key: str, value: Any) -> str:
    """Format "key=value" so load_config parses it back to `value` (str as-is, the rest as JSON, which is YAML)."""
    return f"{key}={value if isinstance(value, str) else json.dumps(value)}"


@dataclass
class Rule:
    """Overrides `set` for runs whose cfg matches all of `when`."""
    when: dict[str, Any]
    set: dict[str, Any]

    def matches(self, cfg: RunConfig) -> bool:
        if unknown := set(self.when) - set(vars(cfg)):
            raise ValueError(f"unknown rule keys: {sorted(unknown)}")
        return all(getattr(cfg, key) == value for key, value in self.when.items())


@dataclass
class GridSpec:
    """Grid YAML: base (config path, absolute after load), set (fixed overrides), grid (key -> values), rules."""
    base: str
    set: dict[str, Any] = field(default_factory=dict)
    grid: dict[str, list] = field(default_factory=dict)
    rules: list[Rule] = field(default_factory=list)

    @classmethod
    def load(cls, path: str) -> "GridSpec":
        with open(path) as file:
            return cls.from_dict(yaml.safe_load(file), path)

    @classmethod
    def from_dict(cls, spec: dict[str, Any], path: str) -> "GridSpec":
        """Build from parsed YAML; `base` is resolved relative to the directory of `path`."""
        if unknown := set(spec) - {"base", "set", "grid", "rules"}:
            raise ValueError(f"unknown grid keys in {path}: {sorted(unknown)}")
        base = os.path.join(os.path.dirname(os.path.abspath(path)), spec.get("base", "default.yaml"))
        return cls(base, spec.get("set") or {}, spec.get("grid") or {},
                   [Rule(rule["when"], rule["set"]) for rule in spec.get("rules") or []])

    def dump(self, path: str, header: str = "") -> None:
        spec = dict(base=self.base, set=self.set, grid=self.grid,
                    rules=[dict(when={k: to_plain(v) for k, v in rule.when.items()},
                                set={k: to_plain(v) for k, v in rule.set.items()}) for rule in self.rules])
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as file:
            file.write(header)
            yaml.safe_dump(spec, file, sort_keys=False)

    @property
    def swept_keys(self) -> list[str]:
        """Grid keys that are hparams, i.e. not run-identity keys like backbone or seed."""
        return [key for key in self.grid if key not in KEY]

    def with_rules(self, rules: Sequence[Rule]) -> "GridSpec":
        """Return a copy with `rules` appended (later rules win)."""
        return replace(self, rules=[*self.rules, *rules])

    def expand(self, overrides: Sequence[str] = ()) -> list[Run]:
        """Return runs in grid order, dropping unavailable (backbone, init) pairs. Bad keys/values raise here."""
        fixed = [_override(key, value) for key, value in self.set.items()]
        keys, value_lists = zip(*self.grid.items(), strict=True) if self.grid else ((), ())
        runs = []
        for grid_values in itertools.product(*value_lists):
            grid_overrides = fixed + [_override(key, value) for key, value in zip(keys, grid_values, strict=True)]
            cfg = load_config(self.base, grid_overrides + list(overrides))
            rule_overrides = [_override(key, value) for rule in self.rules if rule.matches(cfg)
                              for key, value in rule.set.items()]
            all_overrides = grid_overrides + rule_overrides + list(overrides)  # later wins: rules > grid, CLI > all
            cfg = load_config(self.base, all_overrides) if rule_overrides else cfg  # reparse only if rules applied
            if available(cfg.backbone, cfg.init):
                runs.append(Run(self.base, all_overrides, cfg, config_hash(cfg)))
        return runs


def expand(grid_path: str, overrides: Sequence[str] = ()) -> list[Run]:
    return GridSpec.load(grid_path).expand(overrides)


def child_env() -> dict[str, str]:
    """os.environ with SRC_ROOT prepended to PYTHONPATH, so `python -m eo_edge_zoo.*` works without install."""
    return {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [SRC_ROOT, os.environ.get("PYTHONPATH")]))}


NEW_OUT, LEGACY_OUT = os.path.join("saved_models", "eo_edge_zoo", "eurosat"), os.path.join("saved_models", "backbone_bakeoff")


def legacy_results(results_csv: str) -> str | None:
    """Path of the pre-rename bake-off results.csv if it exists and the new one doesn't.

    Without this warning, resuming after the rename would silently restart every run.
    """
    old = results_csv.replace(NEW_OUT, LEGACY_OUT)
    return old if old != results_csv and not os.path.isfile(results_csv) and os.path.isfile(old) else None


def pending(runs: Sequence[Run]) -> list[Run]:
    done = {}  # results_csv -> finished config hashes
    for run in runs:
        if run.cfg.results_csv not in done:
            if old := legacy_results(run.cfg.results_csv):
                log.warning("no %s but found %s: move %s -> %s to resume", run.cfg.results_csv, old,
                            os.path.dirname(old), os.path.dirname(run.cfg.results_csv))
            done[run.cfg.results_csv] = done_hashes(run.cfg.results_csv)
    # A finished FT run is redone if save_ckpt is on but its checkpoint is missing.
    missing_ckpt = lambda run: run.cfg.save_ckpt and run.cfg.mode == "ft" and not os.path.isfile(ckpt_path(run.cfg))
    return [run for run in runs if run.run_id not in done[run.cfg.results_csv] or missing_ckpt(run)]


def _last_line(log_path: str) -> str:
    with open(log_path) as file:
        lines = [line.strip() for line in file if line.strip()]
    return lines[-1] if lines else ""


def _log_failure(run: Run, returncode: int, log_path: str, error: str) -> None:
    append_csv(os.path.join(run.cfg.out_dir, "failures.csv"), pd.DataFrame([dict(
        time=time.strftime("%Y-%m-%d %H:%M:%S"), config_hash=run.run_id, returncode=returncode, error=error,
        overrides=json.dumps(run.overrides), log=log_path)]))


def launch(grid_path: str, overrides: Sequence[str] = (), cmd: Sequence[str] | None = None, dry_run: bool = False,
           timeout_s: float | None = None) -> dict[str, int]:
    """Run the pending runs of a grid YAML and return counts dict(ok, failed, skipped).

    cmd: child argv prefix (default: eo_edge_zoo.train). timeout_s: kill a hung run and record it as a failure.
    """
    return launch_runs(expand(grid_path, overrides), cmd, dry_run, timeout_s)


def launch_runs(runs: Sequence[Run], cmd: Sequence[str] | None = None, dry_run: bool = False,
                timeout_s: float | None = None) -> dict[str, int]:
    """Like launch(), for runs that are already expanded (e.g. ablation.AblationSpec.expand()).

    Runs sharing a config_hash are launched once.
    """
    unique = {}
    for run in runs:
        unique.setdefault(run.run_id, run)  # first run per hash, order kept
    runs = list(unique.values())
    todo = pending(runs)
    counts = dict(ok=0, failed=0, skipped=len(runs) - len(todo))
    log.info("%d runs, %d to do", len(runs), len(todo))
    env = child_env()
    for run_number, run in enumerate(todo, 1):
        cfg = run.cfg
        label = f"[{run_number}/{len(todo)}] {run.describe()} ({run.run_id})"
        if dry_run:
            log.info(label)
            continue
        log_path = os.path.join(cfg.out_dir, "logs", f"{run.run_id}.log")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        argv = [*(cmd or TRAIN_CMD), "--config", run.base, "--set", "progress=false", *run.overrides]
        with open(log_path, "w") as log_file:
            try:
                returncode = subprocess.run(argv, stdout=log_file, stderr=subprocess.STDOUT, env=env,
                                            timeout=timeout_s).returncode
                error = "" if returncode == 0 else _last_line(log_path)
            except subprocess.TimeoutExpired:
                returncode, error = -1, f"timeout after {timeout_s}s"
        counts["ok" if returncode == 0 else "failed"] += 1
        if returncode:
            _log_failure(run, returncode, log_path, error)
        if returncode == 0:
            log.info("%s ok", label)
        else:
            log.warning("%s FAILED rc=%s %s -> %s", label, returncode, error, log_path)
    return counts


def main(argv: Sequence[str] | None = None) -> dict[str, int]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("grid")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="overrides for every run")
    parser.add_argument("--dry-run", action="store_true", help="list pending runs only")
    parser.add_argument("--timeout-h", type=float, help="kill a run after this many hours (logged to failures.csv)")
    args = parser.parse_args(argv)
    setup_logging()
    counts = launch(args.grid, args.set, dry_run=args.dry_run,
                    timeout_s=args.timeout_h and args.timeout_h * 3600)
    print(counts)
    return counts


if __name__ == "__main__":
    main()
