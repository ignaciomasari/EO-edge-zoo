# Usage

Back to [README](../README.md) · see also [Extending](extending.md)

## Setup

```bash
pip install -e ".[geo,nb,edge,test]"    # geo = torchgeo (data download + S2 weights), nb = notebook/plots, edge = ONNX
export EO_EDGE_ZOO_WORK_DIR=/data/work  # optional: root for data cache + outputs (default: ..)
```

Data is cached under `$EO_EDGE_ZOO_WORK_DIR/data/<task>`, and results go to `$EO_EDGE_ZOO_WORK_DIR/saved_models/eo_edge_zoo/<task>`.

## Configs and single runs

`configs/default.yaml` lists every field. Overrides use `key=value` with YAML values:

```bash
python -m eo_edge_zoo.train --set mode=lp backbone=vit_s16 init=s2_ssl frac=0.01 seed=1
python -m eo_edge_zoo.train --config my.yaml --set lr=5e-5 drop_path_rate=0.1 epochs=20
```

```python
from eo_edge_zoo.config import load_config, config_hash
from eo_edge_zoo.train import run

cfg = load_config("configs/default.yaml", ["backbone=resnet50", "init=s2_ssl", "frac=0.1"])
config_hash(cfg)   # run id: depends only on recipe fields (not paths, workers, logging)
row = run(cfg)     # loads the task's data, trains, appends a ResultRow to cfg.results_csv, returns it
```

`RunConfig` validates on construction: unknown keys, an unknown `task`, invalid `mode` / `init` / `aug` / `optimizer` / `sched` values and bad types raise before anything trains. `mode` is `ft` (fine-tune) or `lp` (linear probe), and only the fields of that mode enter the hash.

FT recipe options beyond the defaults:

| key | values | effect |
|---|---|---|
| `optimizer` | `adamw` (default), `adam`, `sgd` | `adam` adds weight decay to the gradient (L2) instead of decoupling it; `sgd` uses momentum 0.9 with Nesterov |
| `sched` | `cosine` (default), `linear`, `constant` | LR shape after the linear warmup |
| `wd_filter` | `true` (default), `false` | `false` also decays norm/bias params, `pos_embed` and `cls_token` |
| `layer_decay` | `1.0` (default, off) or < 1 | layer-wise LR decay with timm's layer groups: lr × layer_decay^(depth below the head) |

These four keys were added after the bake-off ran. At their default value they are left out of the hash, so earlier runs keep their hash and are not redone.

`diagnostics=true` (not part of the hash) also logs the gradient norm before clipping, train accuracy, and the weight drift ‖w − w0‖ / ‖w0‖ from the pretrained weights (overall, 1-d params, weight matrices) to `out_dir/runs/<hash>/metrics.csv`. Read it back with `ablation.read_curves(out_dir, config_hash)`.

## Grids

```yaml
base: default.yaml                     # relative to this file
set: {frac: 0.1, epochs: 30}           # fixed overrides for every run
grid:                                  # cartesian product
  mode: [lp, ft]
  backbone: [resnet50, vit_s16]
  init: [imagenet_rgb, s2_ssl]
  seed: [0, 1, 2]
rules:                                 # optional, per-run overrides (later wins)
  - when: {backbone: vit_s16, init: s2_ssl}
    set: {lr: 5.0e-5}
```

```bash
python -m eo_edge_zoo.grid my_grid.yaml --dry-run           # list pending runs
python -m eo_edge_zoo.grid my_grid.yaml --timeout-h 6       # run; rerun any time to resume
python -m eo_edge_zoo.grid my_grid.yaml --set epochs=2      # override for every run
```

Combinations a backbone doesn't support (e.g. ConvNeXt + S2 SSL) are dropped. Each run logs to `out_dir/logs/<hash>.log`, and failures go to `failures.csv`. From Python: `GridSpec.load(path).expand()` returns the `Run`s, and `launch(path)` runs them.

## Saving fine-tuned weights

Fine-tune runs keep no weights by default. With `save_ckpt=true`, a run saves its final weights, recipe, input normalisation and metrics to `out_dir/ckpt/<config_hash>.pt`. A ResNet-50 checkpoint is about 100 MB, so turn it on for the runs you want to export, not for sweeps. Linear-probe runs never save weights.

```bash
python -m eo_edge_zoo.train --set backbone=resnet50 init=s2_ssl frac=1.0 save_ckpt=true
python -m eo_edge_zoo.grid my_export_grid.yaml --set save_ckpt=true   # reruns finished FT runs that lack weights
```

`save_ckpt` is not part of the config hash. With it on, the grid launcher also reruns finished fine-tune runs whose checkpoint file is missing. The rerun appends a new results row, and `read_results` keeps only the last row per config hash, so seed counts stay correct.

```python
from eo_edge_zoo.checkpoint import load_checkpoint
from eo_edge_zoo.models import preprocess

ckpt = load_checkpoint(path)                                      # rebuilds the arch (no download), loads weights
logits = ckpt.model(preprocess(x_int16, ckpt.spec, False, ckpt.recipe["img_size"]))
ckpt.metrics["top1_test"]                                         # accuracy as logged
```

## INT8 export and accuracy after quantization

```bash
python -m eo_edge_zoo.quantize <out_dir>/ckpt                       # every checkpoint -> <out_dir>/quant.csv + <out_dir>/onnx/
python -m eo_edge_zoo.quantize <out_dir>/ckpt --method percentile --percentile 99.99 --ops compute   # another config, kept alongside
python -m eo_edge_zoo.quantize <out_dir>/ckpt --exclude-k 3         # keep the 3 most damaged layers in float
python -m eo_edge_zoo.quantize <out_dir>/ckpt --out q.csv --onnx-dir onnx_q/ --threads 4
python -m eo_edge_zoo.quantize <out_dir>/ckpt --engine modelopt --effective-bits 8.5   # ModelOpt picks INT8/float per layer
```

One quantization = a checkpoint + a `QuantConfig`, named `<calibration>_<op set>_n<calib_n>_s<calib_seed>_k<exclude_k>` (e.g. `p99.99_compute_n256_s0_k0`):

| option | values |
|---|---|
| `--method`, `--percentile` | `minmax` (range = max\|x\|), `percentile` (clip \|x\| at the percentile, default 99.999), `entropy` (KL-optimal clip) |
| `--ops` | `all`: Q/DQ on inputs and outputs of every op ONNX Runtime can quantize (its default). `compute`: Q/DQ only on the inputs of `Conv` / `MatMul` / `Gemm`, TensorRT's placement; norms, activations, softmax and residual adds read float |
| `--calib-n` | number of train images for calibration (default 256) |
| `--calib-seed` | seed of the calibration draw (default 0, the same draw for every checkpoint), or `ckpt` for the checkpoint's training seed (how quant.csv rows were made before this option existed) |
| `--engine` | `ort` (default): ONNX Runtime PTQ, as below. `modelopt`: see [ModelOpt mixed precision](#modelopt-mixed-precision) |
| `--effective-bits` | `modelopt` only: average weight bits, 8 (every conv/linear INT8) to 16 (all float), default 8.5 |
| `--exclude-k` | measure the SQNR of every quantized activation tensor of the `k=0` model on 16 calibration images (saved as `<int8 file>_sqnr.csv`) and keep the ops around the k worst tensors in float |

Per checkpoint (from `save_ckpt=true` runs):
1. **Export:** FP32 ONNX of the model alone (dynamo exporter, opset 18, dynamic batch), weights in one file: `onnx/<hash>_fp32.onnx`. Band selection, scaling, resize and normalisation stay outside the graph (`models.prep`), so FP32 and INT8 get identical inputs. The export and its val/test predictions (`<hash>_fp32_preds.npz`) are made once and reused by every later config.
2. **Quantize:** ONNX Runtime static post-training quantization (`onnx/<hash>_int8_<config>.onnx`): QDQ format, per-channel symmetric INT8 weights, symmetric INT8 activations, which is what TensorRT expects. Activation ranges are calibrated on seeded samples from the **train** split, one batch at a time (memory stays bounded for the histogram methods); val and test are never used for calibration.
3. **Evaluate:** both models on the full val and test splits, plus CPU latency at batch size 1 (ONNX Runtime CPU provider, `--threads`, default 1; `--latency-iters 0` skips it).

| column | meaning |
|---|---|
| `quant_config`, `quant_engine`, `effective_bits`, `calib_method`, `calib_percentile`, `quant_ops`, `calib_n`, `calib_seed`, `exclude_k` | the config (`calib_seed` empty = checkpoint seed) |
| `excluded_nodes` | `;`-joined ONNX node names kept in float (`exclude_k > 0`); for `modelopt`, the PyTorch conv/linear layers the search kept in float |
| `top1_test_torch` | test top-1 logged by the training run (PyTorch) |
| `top1_val_fp32`, `top1_val_int8` | val top-1 of the FP32 and INT8 ONNX models, for choosing a config |
| `top1_test_fp32`, `top1_test_int8` | test top-1 of the FP32 and INT8 ONNX models. FP32 should match `top1_test_torch` |
| `int8_drop_pp` | FP32 − INT8 on test, percentage points (positive = INT8 worse) |
| `int8_agree` | share of test images where INT8 predicts the same class as FP32 |
| `fp32_MB`, `int8_MB` | ONNX file sizes |
| `ort_fp32_ms`, `ort_int8_ms`, `ort_threads`, `cpu` | median batch-1 CPU latency and where it was measured |
| `status` | `ok`, or `<stage> failed: <error>` (stages: prep, export, fp32 eval, quantize, sensitivity, int8 eval, latency) |

A failure at any stage, including an unreadable checkpoint (`load failed`), is logged and recorded in `status`, and the next checkpoint continues. Re-running skips (checkpoint, `quant_config`) pairs with an `ok` row and retries failed ones; another config adds new rows next to the old ones. A `quant.csv` written before the config columns existed is rewritten in the new schema on the next run (its rows keep `all` ops, no exclusion, checkpoint-seed draws). `quantize.read_quant` keeps the last row per quantization. `analysis.quant_table(read_quant(path))` gives mean ± std over seeds per backbone, init, label fraction, bands, image size and config. Images are prepared and scored one batch at a time, so memory stays bounded at 224 px and 13 bands.

INT8 CPU latency shows ONNX Runtime's INT8 kernels on this CPU, not Jetson speed. The INT8 model is the input for TensorRT on the device (roadmap #16).

### ModelOpt mixed precision

`--engine modelopt` (install `nvidia-modelopt`, e.g. `pip install -e .[modelopt]`; runs on CUDA when available) replaces step 2 with [NVIDIA ModelOpt](https://github.com/NVIDIA/Model-Optimizer)'s `auto_quantize`, so no manual sensitivity check is needed. Named `mtq_b<effective_bits>_n<calib_n>_s<calib_seed>`, e.g. `mtq_b8.5_n256_s0`.

1. BatchNorm is folded into the preceding conv (`torch.fx`), as TensorRT does, so weight scales see the deployed weights.
2. Every conv/linear gets one of two candidates: INT8 (`INT8_DEFAULT_CFG`: symmetric per-channel weights, per-tensor inputs, max calibration on the calibration images) or float. Only these, because Jetson Orin (Ampere) runs INT8 and FP16 but has no FP8.
3. Sensitivity per layer = gradient-based score (cross-entropy on the calibration images and their labels, train split only). Layers stay in float, most sensitive first, until the weights average `--effective-bits` (float counted as 16 bits).
4. The fake-quantized model is exported to QDQ ONNX (`onnx/<hash>_int8_<config>.onnx`, TorchScript exporter, opset 17, dynamic batch) and scored like the ORT model. Weights are stored as float + Q/DQ in the file, so `int8_MB` ≈ `fp32_MB`; TensorRT stores them in INT8.

On the Orin, build with explicit quantization and FP16 for the float layers: `trtexec --onnx=<file> --int8 --fp16 --saveEngine=<file>.engine`. Effective bits measure weight size, not latency: compare `trtexec` latency on the device before keeping a config.

## INT8 quantization ablation

```bash
python -m eo_edge_zoo.quant_ablation --stage factorial --dry-run   # list pending quantizations
for s in factorial calib_n exclude leave_one_out calib_seed; do python -u -m eo_edge_zoo.quant_ablation --stage $s || break; done
```

`configs/quant_ablation.yaml` + `eo_edge_zoo.quant_ablation`, analysed in `notebooks/quant_ablation.ipynb`. It finds a PTQ recipe per backbone for the bake-off's export checkpoints and measures what each part contributes. Stages, in order, each on every checkpoint:

1. `factorial`: every calibration (minmax, percentile 99.9 / 99.99 / 99.999, entropy) × op set (all, compute).
2. `calib_n`: the best factorial config with 1 024 calibration images.
3. `exclude`: the best so far with the k = 1, 3 lowest-SQNR tensors kept in float.
4. `leave_one_out`: the final config with each fix set back to the baseline value.
5. `calib_seed`: the baseline and the final config with two more calibration draws (spread across draws vs across checkpoints).

"Best" = highest mean **val** INT8 top-1 over the backbone's checkpoints (both inits pooled); test is only reported. `quant_ablation.pair_best_table` shows, per (backbone, init), what choosing per init instead would have given on val and test. A stage refuses to start until every quantization of the earlier stages has a row. Results go to `quant_ablation.csv` next to `ckpt/` (same columns as `quant.csv`), ONNX files to the shared `onnx/` directory.

### PTQ fixes for ResNet-50 imagenet_rgb

```bash
for s in diagnose fixes mixed exclude; do python -u -m eo_edge_zoo.ptq_fixes --stage $s || break; done
```

`configs/resnet_ptq_fixes.yaml` + `eo_edge_zoo.ptq_fixes`, analysed in `notebooks/resnet_ptq_fixes.ipynb`. It is the follow-up for the one pair the ablation left above 1 pp. Every ResNet-50 checkpoint runs, with s2_ssl as the control.

1. `diagnose`: fake quantization in PyTorch, with the same scheme as the ORT config. Only weights, only activations, or both are quantized, to see which side loses the accuracy. Rows go to `ptq_fixes_diag.csv`.
2. `fixes`: variants made of `cle` (cross-layer equalization), `adaround` (learned rounding) and `bc` (empirical bias correction), always applied in that order to the BN-folded model. Each is exported to ONNX and quantized and scored by the ablation's ORT path. Rows go to `ptq_fixes.csv`, keyed by (`config_hash`, `variant`, `quant_config`). Fixed models are cached as `onnx/<hash>_<variant>_fixed.pt`.
3. `mixed`: ModelOpt `auto_quantize` at each `effective_bits`, on `mixed_variants` (default: the best variant by val on `target_init`, and `none`). The float layers' names go to `excluded_nodes`.
4. `exclude`: the unfixed model quantized by ORT with `quant`, keeping each of `exclude_sets` (named lists of layer names, shell wildcards allowed) in float. Rows have `quant_config` `<quant>_x-<set>`.

## Experiment tracking (W&B, optional)

`results.csv` is the source of truth: resume, tuning and analysis read only it. With `wandb=true`, each run is also mirrored to Weights & Biases:
- run name = config hash (same id as `results.csv`), job type = `ft` / `lp`, tags = task, backbone, init, mode;
- config = the recipe + `config_hash`;
- fine-tune curves (train loss, learning rate, val metrics if `val_every > 0`) are streamed during training;
- final metrics (`top1_val`, `top1_test`, ...) go to the run summary.

```bash
pip install -e ".[track]" && wandb login
python -m eo_edge_zoo.grid configs/grid.yaml --set wandb=true wandb_project=eo-edge-zoo
WANDB_MODE=offline python -m eo_edge_zoo.train --set wandb=true   # no network: logs under out_dir/wandb, `wandb sync` later
```

The W&B run starts before training, so a missing login fails immediately rather than after training. A run that raises an error, or whose row doesn't reach `results.csv`, is marked failed in W&B. A run killed by the grid's timeout can't close its W&B run, so W&B marks it crashed later. Retries of the same config share a W&B group (the hash). An error while closing the W&B run is logged and never fails the run. `wandb` and `wandb_project` are not part of the config hash, and wandb is never imported when `wandb=false`. On a cluster without a browser, set `WANDB_API_KEY` in the environment instead of `wandb login`.

## Tuning recipes on validation data

```bash
python -m eo_edge_zoo.grid configs/sweep.yaml                    # sweep (e.g. lr × drop_path × wd, one seed)
python -m eo_edge_zoo.tune configs/sweep.yaml configs/grid.yaml  # best val top-1 per (backbone, init) -> tuned.yaml
python -m eo_edge_zoo.grid <out_dir>/tuned.yaml                  # grid + rules with the picks
```

Selection uses `top1_val` only. Runs whose tuned recipe equals the original share its hash and are not rerun.

## Recipe ablations

`configs/ablation.yaml` changes one recipe setting at a time from a base recipe per (backbone, init): optimizer, lr, weight decay, warmup, schedule, layer decay, label smoothing, gradient clipping, batch size, augmentation, stochastic depth, epochs and precision. It has the keys of a grid YAML (they define the base runs) plus `factors: {factor: {variant: {key: value}}}`. A value `x<k>` multiplies the base run's value (`lr: x0.5`), and variants equal to their base recipe are skipped.

```python
from eo_edge_zoo import ablation as ab
from eo_edge_zoo.grid import GridSpec, launch_runs

spec = ab.AblationSpec.load("configs/ablation.yaml").with_rules(GridSpec.load("<out_dir>/tuned.yaml").rules)
runs = spec.expand()          # base run + one run per variant, for every (backbone, init, seed)
launch_runs(runs)             # same launcher as grids: resumable, one subprocess per run
frame = ab.results(runs, spec.changed_keys)
ab.delta_table(frame)         # Δ test top-1 vs the base run of the same seed, mean ± std over seeds
ab.plot_curves(ab.curves(frame, "warmup"), ["lr", "grad_norm", "train_loss", "val_top1"])
```

`notebooks/recipe_ablation.ipynb` runs it and walks through each factor.

## Edge metrics

```bash
python -m eo_edge_zoo.edge_metrics --out edge.csv --img 64 224          # all backbones × {3, 13} bands × image sizes
python -m eo_edge_zoo.edge_metrics --out edge.csv --threads 4 --onnx-dir onnx/   # 4 ORT threads, keep the .onnx files
taskset -c 0 python -m eo_edge_zoo.edge_metrics --out edge.csv                  # pin to one core: steadier CPU latency
```

One row per (backbone, `in_chans`, `img_size`), batch size 1, random weights (these metrics depend only on the architecture and input shape):

| column | meaning |
|---|---|
| `params_M` | parameters (millions) |
| `macs_G` | multiply-accumulates of one forward pass: conv, matmul and attention; elementwise ops ignored |
| `act_mem_MB` | peak bytes of input + activations alive at once in an eager FP32 forward pass, weights excluded. A proxy: runtimes that fuse ops or plan memory use less |
| `orin_fp16_est_ms`, `orin_int8_est_ms` | **estimated, not measured**: roofline latency on a Jetson Orin Nano Super (see below) |
| `ort_ms`, `ort_p95_ms` | median / p95 latency of the FP32 ONNX model (dynamo export, opset 18) on ONNX Runtime's CPU provider, `ort_threads` intra-op threads (default 1) |
| `cpu` | CPU model the `ort_*` columns were measured on |

If export or ONNX Runtime fails for a model, its latency is NaN, a warning is logged, and the other columns are still filled. From Python: `edge_metrics(model, in_chans, img_size)` for any `nn.Module`.

Which columns hold where: `params_M`, `macs_G`, `act_mem_MB` and the `orin_*_est_ms` estimates are computed, so they are identical on any machine. `ort_ms` / `ort_p95_ms` are measured, so they are only comparable between rows from the same `cpu`. Keep the machine quiet (plugged in, other apps closed) and pin one core on CPUs with mixed core types.

### Jetson latency estimate (disclaimer)

> **The `orin_*_est_ms` columns are a model-ranking aid, not Jetson measurements.** They are uncalibrated: no number in this repo has been checked against a real Jetson yet. Use them to compare architectures against each other and to shortlist models; do not quote them as device latency. Measured on-device numbers will replace them (roadmap #16).

How the estimate works: `edge_metrics.op_costs` records every kernel of one eager forward pass with its MACs and the elements it reads and writes (inputs, weights, outputs). `edge_metrics.roofline_ms` then sums, per kernel, the slower of compute time and memory time, plus a fixed launch overhead:

`time = Σ max(MACs / (peak × compute_eff), bytes / (bandwidth × bw_eff)) + overhead`

The target is `edge_metrics.ORIN_NANO_SUPER`: 8.4 T FP16 / 16.7 T INT8 dense tensor-core MAC/s, derived from NVIDIA's 67 sparse INT8 TOPS; 2.1 / 4.2 T MAC/s on CUDA cores, used for depthwise convolutions, which don't map to tensor cores; and 102 GB/s memory bandwidth. Bytes per element are 2 for FP16. For INT8, they are 1 for MAC ops and 2 for the rest (norms, softmax), which TensorRT usually keeps in FP16.

What it captures: at batch size 1 with ~100 GB/s, many layers are limited by memory traffic or launch overhead rather than MACs. That's why depthwise models such as MobileNetV3 and EfficientNet-B0 come out barely faster than ResNet-18 despite 5–10× fewer MACs, and why every model at 64 px is mostly overhead.

What it does not capture, so where it can be wrong:
- **Derates are guesses:** `compute_eff=0.5`, `bw_eff=0.7` and `overhead_s=5 µs` are not fitted to any measurement, so absolute values can be off by a large factor.
- **Fusion is only partly modelled:** views, in-place activations and eval BatchNorm cost nothing, matching TensorRT's usual folding. Every other elementwise op, norm or softmax is charged a full memory pass, whereas TensorRT fuses many of them, so the estimate overstates models with many small ops (ViTs, ConvNeXt, squeeze-excite blocks).
- **No caches, kernel choice or tiling:** small tensors that stay in the 4 MB L2 cache are still charged DRAM bandwidth, and kernel efficiency is assumed equal for every layer shape.
- **No quantization detail:** INT8 assumes every MAC layer quantizes. Layers TensorRT keeps in FP16, and the quantize/dequantize ops between precisions, are ignored.
- **Power mode:** the specs assume MAXN SUPER. Lower power modes run at lower clocks.
- **Attention:** attention is charged its Q, K, V and output traffic, like a fused kernel. Whether TensorRT fuses it on the device depends on the TensorRT version.

To see where a model's estimate comes from kernel by kernel (stage, MACs, activation vs weight bytes, output shape), run `python notebooks/roofline_data.py data.json`. It traces six backbones with the same costing as `op_costs` and writes the JSON behind the roofline explainer page.

To calibrate later: measure a handful of models on the device, check that the ranking agrees (e.g. Spearman correlation), then fit `compute_eff`, `bw_eff` and `overhead_s` with `dataclasses.replace(ORIN_NANO_SUPER, ...)`. For another device, define a new `Device` from its datasheet.

## Analysis

```python
import pandas as pd
from eo_edge_zoo import analysis
from eo_edge_zoo.results import read_results

res = analysis.tag_by_grid(read_results(csv), {"fixed": "configs/grid.yaml", "tuned": tuned_yaml})
agg = analysis.summary(res, bench, split_by=["recipe"])   # mean ± std over seeds (+ throughput)
analysis.table(agg, ["recipe"])                           # wide table: FT/LP × label fraction
analysis.paired_delta(res, "init", "s2_ssl", "imagenet_rgb", split_by=["recipe"])  # seed-paired diff
analysis.ft_lp_gap(res, split_by=["recipe"])
analysis.plot_pareto(agg, ["recipe"])

agg = analysis.summary(res, edge=pd.read_csv("edge.csv"))       # + edge metrics, matched on each run's img_size
analysis.plot_pareto(agg, x="orin_int8_est_ms", xlabel="est. Orin Nano INT8 latency (ms)", maximize_x=False)
```

With `split_by=None`, every hyperparameter that varies in the data becomes its own column, so ad-hoc sweeps are summarised without extra code. Throughput comes from `python -m eo_edge_zoo.bench --out bench.csv`, and edge metrics from `python -m eo_edge_zoo.edge_metrics`. When both are merged, `params_M` comes from the edge table, which accounts for image size (a ViT's position embeddings grow with it).
