"""PTQ fixes for a CNN whose INT8 accuracy stays low after the calibration / op-set ablation, and a diagnosis of
where its INT8 error comes from. Built for ResNet-50 imagenet_rgb (95.2 % INT8 vs 99.1 % FP32 with its best PTQ
config); ResNet-50 s2_ssl (no drop) runs alongside as a control. Analysed in notebooks/resnet_ptq_fixes.ipynb.

Stages (`python -m eo_edge_zoo.ptq_fixes --stage <stage>`, spec in configs/resnet_ptq_fixes.yaml):

1. diagnose: fake quantization in PyTorch on the BN-folded model, the same scheme as the ORT pipeline (per-channel
   symmetric INT8 weights, per-tensor symmetric INT8 activations, same calibration and placement), with only the
   weights, only the activations, or both quantized. Which side loses the accuracy decides which fix should help.
2. fixes: each variant (a "+"-joined set of fixes, always applied in the order cle -> adaround -> bc) changes the
   BN-folded PyTorch model; the result is exported to ONNX and quantized and scored by the same ORT path as the
   ablation (quantize.quantize_int8, quantize.predict), so its numbers compare directly with quant_ablation.csv.
   - cle: cross-layer equalization (Nagel et al. 2019, data-free). Inside each residual block, conv_k -> ReLU ->
     conv_k+1, output channel c of conv_k is divided by s_c and input channel c of conv_k+1 multiplied by s_c, which
     leaves the FP32 function unchanged (ReLU(x / s) = ReLU(x) / s for s > 0) and equalizes per-channel ranges.
   - adaround: learned rounding (Nagel et al. 2020). Each conv/linear, in execution order, learns per weight whether
     to round down or up on the per-channel INT8 grid, minimising its output error on the calibration images. The
     weights are left on the grid that ORT uses, so ORT's own weight quantization keeps them unchanged.
   - bc: empirical bias correction. Each layer's bias absorbs the mean output shift its quantized weights cause on
     the calibration images (against the weights before adaround, if adaround ran).
3. mixed: ModelOpt auto_quantize (quantize.quantize_modelopt) on the spec's mixed_variants (default: the best
   variant and the unfixed model): per layer INT8 or float under an effective-bits budget. 8 bits = every layer
   INT8, the reference for ModelOpt's own (max) activation calibration. The float layers' names are stored in
   excluded_nodes; float_layers_table shows which layers they are and their share of the MACs (layer_macs).
4. exclude: the unfixed model quantized with spec.quant by ORT, with named sets of conv/linear layers kept in float
   (nodes_to_exclude), to find the smallest float set that recovers FP32 with ORT's better calibration. The sets
   come from the layers ModelOpt chose; exclude_table compares them.
"""
import argparse
import fnmatch
import logging
import math
import operator
import os
import re
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from . import quantize as q
from . import setup_logging
from .checkpoint import Checkpoint, load_checkpoint
from .config import DEFAULT_TASK, RunConfig, load_config, work_dir
from .data import Data
from .quantize import QuantConfig
from .results import append_csv
from .tasks import get_task

log = logging.getLogger("eo_edge_zoo.ptq_fixes")  # not __name__: "__main__" under `python -m`
STAGES = ["diagnose", "fixes", "mixed", "exclude"]
FIXES = ("cle", "adaround", "bc")  # also the order they are applied in
DIAG_MODES = ("float", "weights", "activations", "both")
QMAX = 127  # symmetric INT8 as ORT and TensorRT use it: [-127, 127], scale = max|x| / 127
ZETA, GAMMA = 1.1, -0.1  # AdaRound's rectified sigmoid stretch
DIAG_COLS = ["config_hash", "backbone", "init", "seed", "quant_config", "mode", "top1_val", "top1_test", "agree",
             "status"]
FIX_COLS = ["config_hash", "backbone", "init", "seed", "variant", "quant_config", "top1_test_torch", "top1_val_ref",
            "top1_test_ref", "top1_val_fp32", "top1_test_fp32", "top1_val_int8", "top1_test_int8", "int8_drop_pp",
            "int8_agree", "fix_s", "excluded_nodes", "ort_device", "status"]
FIX_KEY = ["config_hash", "variant", "quant_config"]
SELECT = "top1_val_int8"


# --- spec


@dataclass(frozen=True)
class AdaRoundConfig:
    iters: int = 2000         # per layer (the paper uses 10k; most of the gain comes earlier)
    batch_size: int = 32      # calibration images per step
    reg: float = 0.01         # weight of the rounding regulariser (lambda)
    lr: float = 1e-3
    warmup: float = 0.2       # fraction of iters with reconstruction loss only
    beta: tuple[float, float] = (20.0, 2.0)  # regulariser sharpness, annealed from first to second


@dataclass
class PtqFixSpec:
    ckpt_dir: str
    out_dir: str
    onnx_dir: str
    backbone: str
    target_init: str              # the init the fixes are for; the mixed stage selects its variant on it
    quant: QuantConfig            # the ORT config every variant is quantized with (exclude_k 0)
    variants: list[str]
    effective_bits: list[float]
    device: str = "cpu"
    calib_batch: int = q.CALIB_BS
    adaround: AdaRoundConfig = field(default_factory=AdaRoundConfig)
    mixed_variants: list[str] | None = None  # variants the mixed stage runs on; None: none and the best variant
    exclude_sets: dict[str, list[str]] = field(default_factory=dict)  # stage exclude: set name -> layer patterns

    @classmethod
    def load(cls, path: str) -> "PtqFixSpec":
        """Reads the YAML; a null ckpt_dir is the bake-off's <out_dir>/ckpt, a null out_dir the folder holding ckpt/
        and a null onnx_dir onnx/ in it (shared with the ablation, so the original FP32 exports are reused)."""
        with open(path) as file:
            raw = yaml.safe_load(file)
        expand = lambda value: value.replace("{WORK_DIR}", work_dir()) if isinstance(value, str) else value
        ckpt_dir = expand(raw.get("ckpt_dir")) or os.path.join(load_config().out_dir, "ckpt")
        out_dir = expand(raw.get("out_dir")) or os.path.dirname(os.path.abspath(ckpt_dir))
        quant = dict(raw["quant"])
        ada = dict(raw.get("adaround") or {})
        if "beta" in ada:
            ada["beta"] = tuple(ada["beta"])
        spec = cls(ckpt_dir, out_dir, expand(raw.get("onnx_dir")) or os.path.join(out_dir, "onnx"),
                   raw.get("backbone", "resnet50"), raw.get("target_init", "imagenet_rgb"),
                   QuantConfig.from_calib(quant.pop("calib"), **quant), [canonical(v) for v in raw["variants"]],
                   [float(bits) for bits in raw.get("effective_bits") or []], raw.get("device", "cpu"),
                   raw.get("calib_batch", q.CALIB_BS), AdaRoundConfig(**ada),
                   [canonical(v) for v in raw["mixed_variants"]] if raw.get("mixed_variants") else None,
                   {str(name): [str(p) for p in patterns] for name, patterns in (raw.get("exclude_sets") or {}).items()})
        bad = [name for name in spec.exclude_sets if not re.fullmatch(r"[A-Za-z0-9._-]+", name)]
        if bad:
            raise ValueError(f"exclude set names may only use letters, digits, '.', '_' and '-': {bad}")
        if spec.quant.engine != "ort" or spec.quant.exclude_k:
            raise ValueError("quant must be an ORT config with exclude_k 0")
        return spec

    @property
    def diag_csv(self) -> str:
        return os.path.join(self.out_dir, "ptq_fixes_diag.csv")

    @property
    def fixes_csv(self) -> str:
        return os.path.join(self.out_dir, "ptq_fixes.csv")

    def exclude_name(self, set_name: str) -> str:
        """quant_config of an exclude-stage row: spec.quant's name and the set's."""
        return f"{self.quant.name}_x-{set_name}"

    def mixed_configs(self) -> list[QuantConfig]:
        return [QuantConfig(engine="modelopt", effective_bits=bits, calib_n=self.quant.calib_n,
                            calib_seed=self.quant.calib_seed) for bits in self.effective_bits]


def canonical(variant: str) -> str:
    """Variant name with its fixes in application order ("bc+cle" -> "cle+bc"); "none" for no fix."""
    fixes = {fix.strip() for fix in variant.split("+")} - {"none", ""}
    unknown = fixes - set(FIXES)
    if unknown:
        raise ValueError(f"unknown fixes {sorted(unknown)}, expected some of {FIXES}")
    return "+".join(fix for fix in FIXES if fix in fixes) or "none"


# --- model helpers


def folded(model: nn.Module) -> nn.Module:
    """BN-folded copy (quantize.fold_batchnorm) where every conv/linear has a bias, so bias correction can always
    write one and state dicts of fixed models load into a fresh fold."""
    model = q.fold_batchnorm(model)
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)) and layer.bias is None:
            layer.bias = nn.Parameter(torch.zeros(layer.out_channels if isinstance(layer, nn.Conv2d)
                                                  else layer.out_features))
    return model


def weight_scale(w: torch.Tensor) -> torch.Tensor:
    """Per-output-channel symmetric INT8 scale (max|w| / 127), shaped to broadcast against w; 1 for an all-zero
    channel."""
    amax = w.detach().abs().flatten(1).amax(1)
    return torch.where(amax > 0, amax / QMAX, torch.ones_like(amax)).view(-1, *[1] * (w.dim() - 1))


def quantize_weight(w: torch.Tensor) -> torch.Tensor:
    """w rounded to nearest on its per-channel symmetric INT8 grid (what ORT does with per_channel weights)."""
    scale = weight_scale(w)
    return (w / scale).round().clamp(-QMAX, QMAX) * scale


def _layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    return [(name, m) for name, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def _run(layer: nn.Module, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    if isinstance(layer, nn.Conv2d):
        return layer._conv_forward(x, weight, bias)
    return F.linear(x, weight, bias)


def _batches(x: torch.Tensor, batch_size: int) -> Iterator[torch.Tensor]:
    for start in range(0, len(x), batch_size):
        yield x[start:start + batch_size]


class _Stop(Exception):
    """Raised by a hook to end a forward pass early, once the layer of interest has its input."""


def _layer_inputs(model: nn.Module, layer: nn.Module, calib: torch.Tensor, device: str,
                  batch_size: int) -> torch.Tensor:
    """Input of layer for every calibration image, from model as it is now, on device. Stops each forward pass at
    the layer."""
    inputs = []

    def hook(_module, args):
        inputs.append(args[0].detach())
        raise _Stop

    handle = layer.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            for batch in _batches(calib, batch_size):
                try:
                    model(batch.to(device))
                except _Stop:
                    pass
    finally:
        handle.remove()
    return torch.cat(inputs)


def execution_order(model: nn.Module, x: torch.Tensor) -> list[tuple[str, nn.Module]]:
    """Conv/linear layers in the order one forward pass of x runs them."""
    order, names = [], {m: name for name, m in _layers(model)}
    handles = [m.register_forward_pre_hook(lambda module, _args: order.append(module)) for m in names]
    try:
        with torch.no_grad():
            model(x)
    finally:
        for handle in handles:
            handle.remove()
    return [(names[m], m) for m in dict.fromkeys(order)]


# --- fixes


def residual_chains(model: nn.Module) -> list[list[nn.Conv2d]]:
    """conv1 -> conv2 -> ... inside each residual block (timm ResNet naming: <block>.conv<k>), where consecutive convs
    are separated by BN (folded) and ReLU only. Blocks with a grouped conv are skipped."""
    convs = {name: m for name, m in model.named_modules() if isinstance(m, nn.Conv2d)}
    chains = []
    for name in convs:
        match = re.fullmatch(r"(.*\.)conv1", name)
        if not match:
            continue
        chain, k = [convs[name]], 2
        while f"{match.group(1)}conv{k}" in convs:
            chain.append(convs[f"{match.group(1)}conv{k}"])
            k += 1
        if len(chain) > 1 and all(conv.groups == 1 for conv in chain):
            chains.append(chain)
    return chains


@torch.no_grad()
def equalize(model: nn.Module, iters: int = 20) -> int:
    """Cross-layer equalization of every residual_chains pair, in place; returns the number of pairs. For each pair,
    s_c = sqrt(r1_c / r2_c) with r1 = max|W1| of output channel c and r2 = max|W2| of input channel c, so both end up
    at sqrt(r1 r2). Repeated, since a middle conv takes part in two pairs. Needs biases (BN folded) and ReLU between
    the convs."""
    pairs = [(a, b) for chain in residual_chains(model) for a, b in zip(chain, chain[1:], strict=False)]
    for _ in range(iters):
        for a, b in pairs:
            r1 = a.weight.abs().flatten(1).amax(1)
            r2 = b.weight.abs().transpose(0, 1).flatten(1).amax(1)
            s = torch.where((r1 > 0) & (r2 > 0), torch.sqrt(r1 / r2.clamp_min(1e-30)), torch.ones_like(r1))
            a.weight.div_(s.view(-1, 1, 1, 1))
            if a.bias is not None:
                a.bias.div_(s)
            b.weight.mul_(s.view(1, -1, 1, 1))
    return len(pairs)


def _rectified_sigmoid(alpha: torch.Tensor) -> torch.Tensor:
    return (torch.sigmoid(alpha) * (ZETA - GAMMA) + GAMMA).clamp(0, 1)


def adaround_layer(layer: nn.Module, x: torch.Tensor, cfg: AdaRoundConfig = AdaRoundConfig(),
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """Learns the rounding of layer's weights on inputs x (target: the float layer on the same inputs) and writes the
    rounded weights into the layer. Returns the float weights it started from.

    The element with the largest |w| of each channel keeps its nearest rounding (+-127), so max|w| and therefore the
    per-channel scale that ORT computes are unchanged, and every weight stays exactly on ORT's grid."""
    w = layer.weight.detach().clone()
    scale = weight_scale(w)
    w_div = w / scale
    w_floor = torch.floor(w_div)
    rest = w_div - w_floor  # in [0, 1): initialise so that h(alpha) = rest, i.e. the soft weights equal w
    alpha = nn.Parameter(-torch.log((ZETA - GAMMA) / (rest - GAMMA) - 1))
    optimizer = torch.optim.Adam([alpha], lr=cfg.lr)
    bias = None if layer.bias is None else layer.bias.detach()
    warmup = int(cfg.warmup * cfg.iters)
    for step in range(cfg.iters):
        index = torch.randint(len(x), (min(cfg.batch_size, len(x)),), generator=generator).to(x.device)
        xb = x[index]
        with torch.no_grad():
            target = _run(layer, xb, w, bias)
        h = _rectified_sigmoid(alpha)
        out = _run(layer, xb, (w_floor + h).clamp(-QMAX, QMAX) * scale, bias)
        loss = (out - target).pow(2).sum(1).mean()  # squared error summed over channels, mean over the rest
        if step >= warmup:
            progress = (step - warmup) / max(1, cfg.iters - warmup)
            beta = cfg.beta[0] - (cfg.beta[0] - cfg.beta[1]) * progress
            loss = loss + cfg.reg * (1 - (2 * h - 1).abs().pow(beta)).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        w_int = (w_floor + (alpha >= 0).float()).clamp(-QMAX, QMAX).flatten(1)
        top = w_div.abs().flatten(1).argmax(1, keepdim=True)
        w_int.scatter_(1, top, w_div.flatten(1).gather(1, top).round())
        layer.weight.copy_(w_int.view_as(w) * scale)
    return w


def adaround(model: nn.Module, calib: torch.Tensor, cfg: AdaRoundConfig = AdaRoundConfig(), device: str = "cpu",
             batch_size: int = 32, seed: int = 0) -> dict[str, torch.Tensor]:
    """adaround_layer for every conv/linear in execution order, each on the inputs that model (with the layers before
    it already rounded) gives it. Returns the float weights before rounding, by layer name."""
    generator = torch.Generator().manual_seed(seed)
    original = {}
    for name, layer in execution_order(model, calib[:2].to(device)):
        x = _layer_inputs(model, layer, calib, device, batch_size)
        with torch.enable_grad():
            original[name] = adaround_layer(layer, x, cfg, generator)
        del x
    return original


@torch.no_grad()
def bias_correction(model: nn.Module, calib: torch.Tensor, reference: dict[str, torch.Tensor] | None = None,
                    device: str = "cpu", batch_size: int = 32) -> None:
    """Empirical bias correction, in place, layer by layer in execution order: bias -= mean over the calibration
    images (and positions) of layer(x; Q(W)) - layer(x; W_ref), per output channel, with x the layer's input in model
    as corrected so far. Q(W) = the INT8 weights ORT will use (W itself if already on the grid, e.g. after adaround);
    W_ref = reference[name] (the weights before adaround), else the current float W."""
    reference = reference or {}
    for name, layer in execution_order(model, calib[:2].to(device)):
        w = layer.weight
        delta_w = quantize_weight(w) - reference.get(name, w).to(w.device)
        if not delta_w.any():
            continue
        total, count = torch.zeros(w.shape[0], device=w.device, dtype=torch.float64), 0

        def hook(module, args, delta_w=delta_w):
            nonlocal total, count
            shift = _run(module, args[0], delta_w, None)
            dims = [d for d in range(shift.dim()) if d != 1]
            total += shift.double().sum(dims)
            count += shift.numel() // shift.shape[1]
            raise _Stop

        handle = layer.register_forward_pre_hook(hook)
        try:
            for batch in _batches(calib, batch_size):
                try:
                    model(batch.to(device))
                except _Stop:
                    pass
        finally:
            handle.remove()
        layer.bias.sub_((total / count).to(layer.bias.dtype))


def apply_fixes(model: nn.Module, variant: str, calib: torch.Tensor, device: str = "cpu",
                ada: AdaRoundConfig = AdaRoundConfig(), batch_size: int = 32) -> nn.Module:
    """BN-folded copy of model with the variant's fixes applied (cle -> adaround -> bc), on device, eval mode."""
    fixes = canonical(variant).split("+")
    model = folded(model).to(device).eval()
    reference = None
    if "cle" in fixes:
        log.info("cle: %d conv pairs equalized", equalize(model))
    if "adaround" in fixes:
        reference = adaround(model, calib, ada, device, batch_size)
    if "bc" in fixes:
        bias_correction(model, calib, reference, device, batch_size)
    return model


# --- diagnosis: fake quantization in PyTorch


def _add_fed_relus(model: nn.Module) -> list[nn.Module]:
    """ReLU modules whose input is a residual add (the add's output tensor), found in the fx graph of a folded
    model; empty if the model is not a GraphModule."""
    graph = getattr(model, "graph", None)
    if graph is None:
        return []
    modules, found = dict(model.named_modules()), []
    for node in graph.nodes:
        if node.op == "call_module" and isinstance(modules.get(node.target), nn.ReLU) and node.args:
            source = node.args[0]
            if getattr(source, "op", None) == "call_function" and source.target in (operator.add, operator.iadd,
                                                                                     torch.add):
                found.append(modules[node.target])
    return found


class ActivationQuant:
    """Per-tensor symmetric INT8 fake quantization of activations, at the places ORT puts Q/DQ: inputs of every
    conv/linear, and with ops="all" also their outputs and the outputs of residual adds. Ranges are calibrated like
    QuantConfig: max|x| (minmax) or the given percentile of |x| from a 2048-bin histogram."""

    def __init__(self, model: nn.Module, ops: str = "all", percentile: float | None = None):
        self.percentile = percentile
        self.points: list[tuple[nn.Module, str]] = []
        for _, layer in _layers(model):
            self.points.append((layer, "in"))
            if ops == "all":
                self.points.append((layer, "out"))
        if ops == "all":
            self.points += [(relu, "in") for relu in _add_fed_relus(model)]
        self.amax = [0.0] * len(self.points)
        self.hist: list[torch.Tensor | None] = [None] * len(self.points)
        self.scale: list[float] = [1.0] * len(self.points)
        self.mode = "off"
        self.handles = []
        for i, (module, where) in enumerate(self.points):
            if where == "in":
                self.handles.append(module.register_forward_pre_hook(
                    lambda _m, args, i=i: (self._visit(i, args[0]), *args[1:])))
            else:
                self.handles.append(module.register_forward_hook(lambda _m, _args, out, i=i: self._visit(i, out)))

    def _visit(self, i: int, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "max":
            self.amax[i] = max(self.amax[i], float(x.detach().abs().max()))
        elif self.mode == "hist" and self.amax[i] > 0:
            hist = torch.histc(x.detach().abs().float(), bins=2048, min=0, max=self.amax[i])
            self.hist[i] = hist if self.hist[i] is None else self.hist[i] + hist
        elif self.mode == "quant":
            return (x / self.scale[i]).round().clamp(-QMAX, QMAX) * self.scale[i]
        return x

    def calibrate(self, run: Callable[[], None]) -> None:
        """run() feeds the calibration images through the model (once, or twice with a percentile)."""
        self.mode = "max"
        run()
        if self.percentile is not None:
            self.mode = "hist"
            run()
        for i, amax in enumerate(self.amax):
            threshold = amax
            if self.percentile is not None and self.hist[i] is not None:
                cdf = self.hist[i].cumsum(0) / self.hist[i].sum()
                index = int(torch.searchsorted(cdf, torch.tensor(self.percentile / 100, device=cdf.device)))
                threshold = amax * min(index + 1, 2048) / 2048
            self.scale[i] = threshold / QMAX if threshold > 0 else 1.0
        self.mode = "quant"

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()


def _torch_predict(model: nn.Module, batches: Iterator[np.ndarray], device: str) -> np.ndarray:
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(np.ascontiguousarray(b, np.float32)).to(device)).argmax(1)
                               .cpu().numpy() for b in batches])


def fake_quant_predictions(model: nn.Module, mode: str, calib: torch.Tensor, splits: dict[str, Callable],
                           qcfg: QuantConfig, device: str = "cpu", batch_size: int = 32) -> dict[str, np.ndarray]:
    """Predictions per split of the BN-folded copy of model with mode in DIAG_MODES quantized (fake quantization in
    float). splits maps a split name to a function returning a fresh iterator of prepped batches."""
    if mode not in DIAG_MODES:
        raise ValueError(f"mode must be one of {DIAG_MODES}")
    if qcfg.method == "entropy":
        raise ValueError("the PyTorch simulation supports minmax and percentile calibration only")
    model = folded(model).to(device).eval()
    if mode in ("weights", "both"):
        with torch.no_grad():
            for _, layer in _layers(model):
                layer.weight.copy_(quantize_weight(layer.weight))
    acts = None
    if mode in ("activations", "both"):
        acts = ActivationQuant(model, qcfg.ops, qcfg.percentile if qcfg.method == "percentile" else None)

        def run():
            with torch.no_grad():
                for batch in _batches(calib, batch_size):
                    model(batch.to(device))
        acts.calibrate(run)
    try:
        return {split: _torch_predict(model, make(), device) for split, make in splits.items()}
    finally:
        if acts is not None:
            acts.remove()


# --- running checkpoints


def _calib(data: Data, ckpt: Checkpoint, qcfg: QuantConfig) -> torch.Tensor:
    seed = ckpt.recipe["seed"] if qcfg.calib_seed is None else qcfg.calib_seed
    x = data["train"][0][q.calib_idx(data, qcfg.calib_n, seed)]
    return torch.from_numpy(np.concatenate(list(q._prepped(x, ckpt))))


def _meta(ckpt: Checkpoint) -> dict[str, Any]:
    return dict(config_hash=ckpt.config_hash, backbone=ckpt.recipe["backbone"], init=ckpt.recipe["init"],
                seed=ckpt.recipe["seed"])


def _error(row: dict, stage: str, error: Exception, name: str) -> dict:
    message = str(error).strip().splitlines()[0][:300] if str(error).strip() else ""
    row["status"] = f"{stage} failed: {type(error).__name__}: {message}"
    log.warning("%s: %s", name, row["status"])
    return row


def diagnose_checkpoint(path: str, data: Data, qcfg: QuantConfig, device: str = "cpu",
                        modes: Sequence[str] = DIAG_MODES) -> list[dict]:
    """DIAG_COLS rows, one per mode, for one checkpoint. agree = share of test predictions equal to float's."""
    rows, preds_float = [], None
    try:
        ckpt = load_checkpoint(path)
        task = get_task(ckpt.recipe.get("task", DEFAULT_TASK))
        calib = _calib(data, ckpt, qcfg)
        splits = {split: (lambda split=split: q._prepped(data[split][0], ckpt)) for split in ("val", "test")}
    except Exception as error:
        return [_error(dict.fromkeys(DIAG_COLS, math.nan) | dict(quant_config=qcfg.name, mode=mode,
                                                                 config_hash=os.path.basename(path)[:-3]),
                       "load", error, os.path.basename(path)) for mode in modes]
    for mode in ["float", *(m for m in modes if m != "float")]:
        row = dict.fromkeys(DIAG_COLS, math.nan) | _meta(ckpt) | dict(quant_config=qcfg.name, mode=mode)
        try:
            preds = fake_quant_predictions(ckpt.model, mode, calib, splits, qcfg, device)
            if mode == "float":
                preds_float = preds
            row.update(top1_val=task.score(torch.from_numpy(preds["val"]), data["val"][1]),
                       top1_test=task.score(torch.from_numpy(preds["test"]), data["test"][1]),
                       agree=float((preds["test"] == preds_float["test"]).mean()) if preds_float else math.nan,
                       status="ok")
        except Exception as error:
            _error(row, mode, error, os.path.basename(path))
        if mode in modes:
            rows.append(row)
            log.info("%s %s %s seed=%s %s: test %.4f (%s)", ckpt.config_hash, row["backbone"], row["init"],
                     row["seed"], mode, row["top1_test"], row["status"])
    return rows


def _tag(variant: str) -> str:
    return "fold" if variant == "none" else variant.replace("+", "-")


def fixed_model(ckpt: Checkpoint, variant: str, calib: torch.Tensor, onnx_dir: str, device: str,
                ada: AdaRoundConfig) -> tuple[nn.Module, float]:
    """The variant's model, from its cached state dict (<onnx_dir>/<hash>_<variant>_fixed.pt) or made and cached;
    returns it on CPU and the seconds the fixes took (0 if cached)."""
    cache = os.path.join(onnx_dir, f"{ckpt.config_hash}_{_tag(variant)}_fixed.pt")
    if os.path.isfile(cache):
        model = folded(ckpt.model)
        model.load_state_dict(torch.load(cache, map_location="cpu", weights_only=True))
        return model.eval(), 0.0
    start = time.perf_counter()
    model = apply_fixes(ckpt.model, variant, calib, device, ada).cpu().eval()
    seconds = time.perf_counter() - start
    os.makedirs(onnx_dir, exist_ok=True)
    torch.save(model.state_dict(), cache + ".tmp")
    os.replace(cache + ".tmp", cache)
    return model, seconds


def match_layers(patterns: Sequence[str], layers: Sequence[str]) -> list[str]:
    """Layer names matching any of the shell-style patterns, in the order of layers; a pattern that matches nothing
    raises, so a typo cannot silently keep fewer layers in float."""
    unmatched = [p for p in patterns if not fnmatch.filter(layers, p)]
    if unmatched:
        raise ValueError(f"no conv/linear layer matches {unmatched}")
    return [name for name in layers if any(fnmatch.fnmatchcase(name, p) for p in patterns)]


def onnx_nodes_for(onnx_path: str, layers: Sequence[str]) -> list[str]:
    """Names of the Conv/Gemm/MatMul nodes of an exported model that use the weights of the given conv/linear
    modules (the export names each weight initializer <module>.weight); raises if a layer has no node."""
    import onnx

    by_weight = {name + ".weight": name for name in layers}
    found = {}
    for node in onnx.load(onnx_path, load_external_data=False).graph.node:
        if node.op_type in ("Conv", "Gemm", "MatMul"):
            for name in node.input[1:2]:
                if name in by_weight:
                    found[by_weight[name]] = node.name
    missing = [name for name in layers if name not in found]
    if missing:
        raise ValueError(f"no ONNX node uses the weights of {missing}")
    return [found[name] for name in layers]


def fix_checkpoint(path: str, variant: str, data: Data, spec: PtqFixSpec, qcfg: QuantConfig | None = None,
                   exclude: str | None = None) -> dict:
    """FIX_COLS row for one checkpoint, variant and quantization (spec.quant if qcfg is None; a modelopt qcfg runs
    quantize_modelopt on the fixed model). exclude names one of spec.exclude_sets: its layers stay in float in the
    ORT quantization (quant_config spec.exclude_name(exclude), layer names in excluded_nodes). *_ref = the original
    model's FP32 ONNX (shared with the ablation), *_fp32 = the fixed model before quantization, int8_drop_pp and
    int8_agree are against the reference. Never raises."""
    qcfg = qcfg or spec.quant
    qname = spec.exclude_name(exclude) if exclude else qcfg.name
    row = dict.fromkeys(FIX_COLS, math.nan) | dict(config_hash=os.path.basename(path)[:-3], variant=variant,
                                                   quant_config=qname, ort_device=spec.device)
    stage = "load"
    try:
        ckpt = load_checkpoint(path)
        task = get_task(ckpt.recipe.get("task", DEFAULT_TASK))
        row.update(_meta(ckpt), top1_test_torch=ckpt.metrics["top1_test"])
        calib = _calib(data, ckpt, qcfg)
        x_single = calib[:1].numpy()
        score = lambda preds, split: task.score(torch.from_numpy(preds[split]), data[split][1])
        stage = "reference"
        os.makedirs(spec.onnx_dir, exist_ok=True)
        ref_path = os.path.join(spec.onnx_dir, f"{ckpt.config_hash}_fp32.onnx")
        if not os.path.isfile(ref_path):
            q.export_fp32(ckpt.model, torch.from_numpy(x_single), ref_path)
        preds_ref = q._fp32_predictions(ref_path, data, ckpt, spec.device)
        row.update(top1_val_ref=score(preds_ref, "val"), top1_test_ref=score(preds_ref, "test"))
        stage = "fix"
        model, row["fix_s"] = fixed_model(ckpt, variant, calib, spec.onnx_dir, spec.device, spec.adaround)
        stem = os.path.join(spec.onnx_dir, f"{ckpt.config_hash}_{_tag(variant)}")
        fp32_path = stem + "_fp32.onnx"
        if not os.path.isfile(fp32_path):
            stage = "export"
            q.export_fp32(model, torch.from_numpy(x_single), fp32_path)
        stage = "fp32 eval"
        preds_fp32 = q._fp32_predictions(fp32_path, data, ckpt, spec.device)
        row.update(top1_val_fp32=score(preds_fp32, "val"), top1_test_fp32=score(preds_fp32, "test"))
        stage = "quantize"
        int8_path = f"{stem}_int8_{qname}.onnx"
        nodes = []
        if exclude:
            layers = match_layers(spec.exclude_sets[exclude], [name for name, _ in _layers(model)])
            nodes = onnx_nodes_for(fp32_path, layers)
            row["excluded_nodes"] = ";".join(layers)
        if qcfg.engine == "modelopt":
            labels = data["train"][1][q.calib_idx(data, qcfg.calib_n, qcfg.calib_seed or 0)]
            row["excluded_nodes"] = ";".join(q.quantize_modelopt(model, calib.numpy(), labels, int8_path,
                                                                 qcfg.effective_bits))
        else:
            q.quantize_int8(fp32_path, int8_path, calib.numpy(), qcfg.method, spec.calib_batch,
                            percentile=qcfg.percentile, op_types=qcfg.op_types, nodes_to_exclude=nodes,
                            device=spec.device)
        stage = "int8 eval"
        preds = {split: q.predict(int8_path, q._prepped(data[split][0], ckpt), device=spec.device)
                 for split in ("val", "test")}
        row.update(top1_val_int8=score(preds, "val"), top1_test_int8=score(preds, "test"),
                   int8_agree=float((preds["test"] == preds_ref["test"]).mean()))
        row["int8_drop_pp"] = 100 * (row["top1_test_ref"] - row["top1_test_int8"])
        row["status"] = "ok"
    except Exception as error:
        _error(row, stage, error, f"{os.path.basename(path)} {variant} {qname}")
    return row


# --- stages


class Runner:
    """The spec's checkpoints of spec.backbone, the stages' jobs and their CSVs."""

    def __init__(self, spec: PtqFixSpec):
        self.spec = spec
        self.ckpts = []
        for path in sorted(q.checkpoints(spec.ckpt_dir)):
            recipe = torch.load(path, map_location="cpu", weights_only=True)["recipe"]
            if recipe["backbone"] == spec.backbone:
                self.ckpts.append(path)
        self._data: Data | None = None

    def data(self) -> Data:
        if self._data is None:
            task = DEFAULT_TASK
            self._data = get_task(task).load(RunConfig(task=task).data_root)
        return self._data

    def diag(self) -> pd.DataFrame:
        return _read(self.spec.diag_csv, DIAG_COLS).drop_duplicates(["config_hash", "quant_config", "mode"], keep="last")

    def fixes(self) -> pd.DataFrame:
        return _read(self.spec.fixes_csv, FIX_COLS).drop_duplicates(FIX_KEY, keep="last")

    def best_variant(self) -> str:
        """Variant with the highest mean val INT8 top-1 on spec.target_init (ORT, spec.quant); first in spec order
        on ties."""
        ok = self.fixes()
        ok = ok[(ok.status == "ok") & (ok.init == self.spec.target_init) & (ok.quant_config == self.spec.quant.name)]
        means = ok.groupby("variant")[SELECT].mean()
        scored = [(means[v], -i, v) for i, v in enumerate(self.spec.variants) if v in means]
        if not scored:
            raise RuntimeError("no ok rows from the fixes stage: run it first")
        return max(scored)[2]

    def run(self, stage: str) -> pd.DataFrame:
        spec = self.spec
        if stage == "diagnose":
            done = self.diag()
            done = set(done.config_hash[done.status == "ok"])
            todo = [p for p in self.ckpts if os.path.basename(p)[:-3] not in done]
            log.info("diagnose: %d checkpoints, %d to do -> %s", len(self.ckpts), len(todo), spec.diag_csv)
            for number, path in enumerate(todo, 1):
                log.info("[%d/%d] %s ...", number, len(todo), os.path.basename(path))
                append_csv(spec.diag_csv, pd.DataFrame(diagnose_checkpoint(path, self.data(), spec.quant,
                                                                           spec.device)).reindex(columns=DIAG_COLS))
            return self.diag()
        if stage == "fixes":
            jobs = [(path, variant, None, None) for variant in spec.variants for path in self.ckpts]
        elif stage == "mixed":
            variants = spec.mixed_variants or list(dict.fromkeys(["none", self.best_variant()]))
            log.info("mixed: ModelOpt on %s", " and ".join(variants))
            jobs = [(path, variant, qcfg, None) for variant in variants for qcfg in spec.mixed_configs()
                    for path in self.ckpts]
        elif stage == "exclude":
            if not spec.exclude_sets:
                raise ValueError("stage exclude needs exclude_sets in the spec")
            jobs = [(path, "none", None, name) for name in spec.exclude_sets for path in self.ckpts]
        else:
            raise ValueError(f"stage must be one of {STAGES}")
        q.ort_providers(spec.device)
        frame = self.fixes()
        done = set(map(tuple, frame.loc[frame.status == "ok", FIX_KEY].values.tolist()))
        qname = lambda c, x: spec.exclude_name(x) if x else (c or spec.quant).name
        todo = [(p, v, c, x) for p, v, c, x in jobs if (os.path.basename(p)[:-3], v, qname(c, x)) not in done]
        log.info("%s: %d runs, %d to do -> %s (ORT on %s)", stage, len(jobs), len(todo), spec.fixes_csv, spec.device)
        for number, (path, variant, qcfg, exclude) in enumerate(todo, 1):
            log.info("[%d/%d] %s %s %s ...", number, len(todo), os.path.basename(path), variant, qname(qcfg, exclude))
            row = fix_checkpoint(path, variant, self.data(), spec, qcfg, exclude)
            append_csv(spec.fixes_csv, pd.DataFrame([row]).reindex(columns=FIX_COLS))
            log.info("[%d/%d] %s %s seed=%s %s %s: test ref %.4f fp32 %.4f -> int8 %.4f (%s)", number, len(todo),
                     row["backbone"], row["init"], row["seed"], variant, row["quant_config"], row["top1_test_ref"],
                     row["top1_test_fp32"], row["top1_test_int8"], row["status"])
        return self.fixes()


def _read(path: str, columns: list[str]) -> pd.DataFrame:
    if not os.path.isfile(path):
        return pd.DataFrame(columns=columns)
    return pd.read_csv(path, dtype={"config_hash": str}).reindex(columns=columns)


# --- analysis


def _fmt(mean: float, std: float, decimals: int = 1) -> str:
    return f"{mean:.{decimals}f} ± {0 if pd.isna(std) else std:.{decimals}f}"


def diagnosis_table(diag: pd.DataFrame) -> pd.DataFrame:
    """Per init: test top-1 % per mode (mean ± std over seeds) and the drop of each quantized mode vs float in pp,
    paired per checkpoint. 'weights + activations' = the sum of the two separate drops, to compare with 'both'."""
    ok = diag[diag.status == "ok"]
    wide = 100 * ok.pivot_table(index=["backbone", "init", "config_hash"], columns="mode", values="top1_test")
    rows = []
    for (backbone, init), d in wide.groupby(level=["backbone", "init"]):
        row = dict(backbone=backbone, init=init, n=len(d))
        for mode in DIAG_MODES:
            if mode in d:
                row[f"{mode} %"] = _fmt(d[mode].mean(), d[mode].std())
        for mode in DIAG_MODES[1:]:
            if mode in d:
                drop = d["float"] - d[mode]
                row[f"drop {mode} pp"] = _fmt(drop.mean(), drop.std())
        if {"weights", "activations"} <= set(d):
            parts = 2 * d["float"] - d["weights"] - d["activations"]
            row["weights + activations pp"] = _fmt(parts.mean(), parts.std())
        rows.append(row)
    return pd.DataFrame(rows).set_index(["backbone", "init"])


def _paired(frame: pd.DataFrame, a: str, b: str, quant_config: str, metric: str = "top1_test_int8") -> pd.Series:
    ok = frame[(frame.status == "ok") & (frame.quant_config == quant_config)]
    wide = ok.pivot_table(index="config_hash", columns="variant", values=metric)
    if a not in wide or b not in wide:
        return pd.Series(dtype=float)
    return 100 * (wide[a] - wide[b]).dropna()


def variants_table(frame: pd.DataFrame, quant_config: str, metric: str = "top1_test_int8") -> pd.DataFrame:
    """Per init and variant (quantized with quant_config): FP32 of the fixed model, INT8 % (mean ± std over seeds),
    drop vs the original FP32, and Δ vs variant none (pp, paired per checkpoint)."""
    ok = frame[(frame.status == "ok") & (frame.quant_config == quant_config)]
    rows = []
    for (init, variant), d in ok.groupby(["init", "variant"], sort=False):
        delta = _paired(frame[frame.init == init], variant, "none", quant_config, metric)
        rows.append({"init": init, "variant": variant,
                     "FP32 fixed %": _fmt(100 * d.top1_test_fp32.mean(), 100 * d.top1_test_fp32.std(), 2),
                     "INT8 %": _fmt(100 * d[metric].mean(), 100 * d[metric].std()),
                     "drop pp": _fmt(d.int8_drop_pp.mean(), d.int8_drop_pp.std()),
                     "Δ vs none pp": _fmt(delta.mean(), delta.std()) if len(delta) else "",
                     "fix s": round(d.fix_s.max(), 1), "n": len(d)})
    return pd.DataFrame(rows).set_index(["init", "variant"]) if rows else pd.DataFrame()


def ladder_table(frame: pd.DataFrame, steps: Sequence[str], quant_config: str,
                 metric: str = "top1_test_int8") -> pd.DataFrame:
    """Per init: the variants of steps in order, INT8 % and the gain of each step over the previous one (pp,
    paired per checkpoint)."""
    rows = []
    for init, by_init in frame[frame.status == "ok"].groupby("init"):
        previous = None
        for variant in steps:
            d = by_init[(by_init.variant == variant) & (by_init.quant_config == quant_config)]
            if d.empty:
                continue
            delta = _paired(by_init, variant, previous, quant_config, metric) if previous else pd.Series(dtype=float)
            rows.append({"init": init, "step": variant, "INT8 %": _fmt(100 * d[metric].mean(), 100 * d[metric].std()),
                         "Δ pp": _fmt(delta.mean(), delta.std()) if len(delta) else "",
                         "drop pp": round(d.int8_drop_pp.mean(), 2), "n": len(d)})
            previous = variant
    return pd.DataFrame(rows).set_index(["init", "step"]) if rows else pd.DataFrame()


def _float_names(excluded: pd.Series) -> pd.Series:
    return excluded.fillna("").map(lambda s: [n for n in s.split(";") if n])


def mixed_table(frame: pd.DataFrame, spec: PtqFixSpec, metric: str = "top1_test_int8",
                macs: pd.Series | None = None) -> pd.DataFrame:
    """Per init, variant and quantization: the ORT config of the fixes stage next to every ModelOpt budget, with the
    number of conv/linear layers ModelOpt kept in float and, given macs (layer_macs), their share of the MACs."""
    names = [spec.quant.name, *(c.name for c in spec.mixed_configs())]
    ok = frame[(frame.status == "ok") & frame.quant_config.isin(names)]
    ok = ok[ok.variant.isin(ok.loc[ok.quant_config != spec.quant.name, "variant"].unique())]
    rows = []
    for (init, variant, name), d in ok.groupby(["init", "variant", "quant_config"]):
        names_per_run = _float_names(d.excluded_nodes)
        row = {"init": init, "variant": variant, "quant": name,
               "INT8 %": _fmt(100 * d[metric].mean(), 100 * d[metric].std()),
               "drop pp": round(d.int8_drop_pp.mean(), 2), "float layers": round(names_per_run.map(len).mean(), 1)}
        if macs is not None:
            share = names_per_run.map(lambda names: 100 * macs.reindex(names).fillna(0).sum() / macs.sum())
            row["float MACs %"] = round(share.mean(), 1)
        rows.append(row | {"n": len(d)})
    order = {name: i for i, name in enumerate(names)}
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    return d.sort_values(["init", "variant", "quant"], key=lambda s: s.map(order) if s.name == "quant" else s) \
        .set_index(["init", "variant", "quant"])


def layer_macs(model: nn.Module, x: torch.Tensor) -> pd.Series:
    """MACs of every conv/linear for one input image x (shape 1 x C x H x W), in execution order, named as
    quantize_modelopt names its float layers (the BN-folded fold of model). The architecture alone sets them, so one
    checkpoint per backbone is enough."""
    model = q.fold_batchnorm(folded(model)).eval()
    macs, hooks = {}, []
    for name, layer in _layers(model):
        def hook(module, args, out, name=name):  # per output element: one weight row (in/groups x kh x kw)
            macs[name] = out[0].numel() * module.weight[0].numel()
        hooks.append(layer.register_forward_hook(hook))
    try:
        with torch.no_grad():
            model(x[:1])
    finally:
        for handle in hooks:
            handle.remove()
    return pd.Series(macs, name="macs", dtype=float)


def float_layers_table(frame: pd.DataFrame, spec: PtqFixSpec, macs: pd.Series, init: str | None = None,
                       variant: str = "none") -> pd.DataFrame:
    """Layers ModelOpt kept in float for one init and variant (default: spec.target_init, unfixed), in execution
    order: per budget, in how many seeds the layer was float ("2/3"), and the layer's share of the model's MACs."""
    init = init or spec.target_init
    names = [c.name for c in spec.mixed_configs()]
    ok = frame[(frame.status == "ok") & (frame.init == init) & (frame.variant == variant)
               & frame.quant_config.isin(names)]
    columns = {}
    for name in names:
        d = ok[ok.quant_config == name]
        if len(d):
            counts = pd.Series([n for run in _float_names(d.excluded_nodes) for n in run]).value_counts()
            columns[name] = counts.astype(str) + f"/{len(d)}"
    if not columns:
        return pd.DataFrame()
    table = pd.DataFrame(columns)
    order = [n for n in macs.index if n in table.index] + [n for n in table.index if n not in macs.index]
    table = table.reindex(order).fillna("")
    table.insert(0, "MACs %", (100 * macs.reindex(order) / macs.sum()).round(2))
    table.index.name = "layer"
    return table


def exclude_table(frame: pd.DataFrame, spec: PtqFixSpec, macs: pd.Series | None = None,
                  metric: str = "top1_test_int8") -> pd.DataFrame:
    """Per init: the unfixed model with spec.quant and nothing in float, then each exclude set (spec order), with
    the number of float layers and, given macs (layer_macs), their share of the MACs."""
    names = {spec.quant.name: "(none)"} | {spec.exclude_name(n): n for n in spec.exclude_sets}
    ok = frame[(frame.status == "ok") & (frame.variant == "none") & frame.quant_config.isin(names)]
    rows = []
    for (init, qname), d in ok.groupby(["init", "quant_config"]):
        layers = _float_names(d.excluded_nodes)
        row = {"init": init, "float set": names[qname],
               "INT8 %": _fmt(100 * d[metric].mean(), 100 * d[metric].std()),
               "drop pp": round(d.int8_drop_pp.mean(), 2), "float layers": round(layers.map(len).mean(), 1)}
        if macs is not None:
            row["float MACs %"] = round(layers.map(lambda n: 100 * macs.reindex(n).fillna(0).sum() / macs.sum())
                                        .mean(), 1)
        rows.append(row | {"n": len(d)})
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    order = {name: i for i, name in enumerate(names.values())}
    return d.sort_values(["init", "float set"], key=lambda s: s.map(order) if s.name == "float set" else s) \
        .set_index(["init", "float set"])


def main(argv: Sequence[str] | None = None) -> pd.DataFrame:
    from .grid import REPO_ROOT

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", default=os.path.join(REPO_ROOT, "configs", "resnet_ptq_fixes.yaml"))
    parser.add_argument("--stage", choices=STAGES, required=True)
    args = parser.parse_args(argv)
    setup_logging()
    return Runner(PtqFixSpec.load(args.spec)).run(args.stage)


if __name__ == "__main__":
    main()
