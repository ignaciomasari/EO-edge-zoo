"""Edge proxy metrics at bs1, from architecture and input shape only (weights don't matter).

Params, MACs, peak activation memory, CPU ONNX Runtime FP32 latency and a Jetson Orin Nano roofline latency estimate
(uncalibrated, see docs/usage.md).
`python -m eo_edge_zoo.edge_metrics --out edge.csv --img 64 224`
"""
import argparse
import gc
import logging
import os
import platform
import tempfile
import time
import weakref
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils.flop_counter import FlopCounterMode, flop_registry

from . import setup_logging
from .models import BACKBONES

log = logging.getLogger("eo_edge_zoo.edge_metrics")  # not __name__: "__main__" under `python -m`


def count_params(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())


def count_macs(model: nn.Module, x: torch.Tensor) -> int:
    """MACs of one forward pass (conv, matmul, attention; elementwise ops ignored), i.e. torch FLOPs / 2."""
    with torch.inference_mode(), FlopCounterMode(display=False) as counter:
        model.eval()(x)
    return counter.get_total_flops() // 2


class _LiveStorages(TorchDispatchMode):
    """Tracks peak bytes of op-allocated storages alive at once. In-place ops and views reuse storage: not counted."""

    def __init__(self, ignore: set[int], start: int = 0):
        super().__init__()
        self.ignore, self.live, self.current, self.peak = ignore, set(), start, start

    def _free(self, ptr: int, nbytes: int) -> None:
        self.live.discard(ptr)
        self.current -= nbytes

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for tensor in tree_leaves(out):
            if not isinstance(tensor, torch.Tensor):
                continue
            storage = tensor.untyped_storage()
            ptr, nbytes = storage.data_ptr(), storage.nbytes()
            if ptr in self.live or ptr in self.ignore or nbytes == 0:
                continue
            self.live.add(ptr)
            self.current += nbytes
            self.peak = max(self.peak, self.current)
            weakref.finalize(storage, self._free, ptr, nbytes)
        return out


def peak_act_bytes(model: nn.Module, x: torch.Tensor) -> int:
    """Peak bytes of input plus activations during one eager forward pass (weights excluded).

    Only a proxy: eager mode has no fusion or memory planning, and op-internal workspaces are invisible."""
    weights = {tensor.untyped_storage().data_ptr() for tensor in [*model.parameters(), *model.buffers()]}
    with torch.inference_mode():
        model.eval()
        tracker = _LiveStorages(weights | {x.untyped_storage().data_ptr()}, start=x.untyped_storage().nbytes())
        with tracker:
            out = model(x)
        peak = tracker.peak
        del out
    return peak


@dataclass(frozen=True)
class OpCost:
    """One kernel of an eager forward pass: its MACs and elements moved (inputs incl. weights, plus outputs)."""
    op: str
    macs: int
    float_elems: int  # float tensors only; int ones (e.g. max-pool indices) aren't produced by TensorRT
    depthwise: bool   # conv with groups == in_channels: runs on CUDA cores, not tensor cores


def _is_free(func, args) -> bool:
    """True if a TensorRT-like runtime launches no kernel for this op: views and reshapes, in-place ops (activation
    fused into its producer), batch norm (folded into the conv) and allocations (no tensor input)."""
    return (func.is_view or func._schema.is_mutable or "batch_norm" in func.__name__ or "_unsafe_view" in func.__name__
            or not any(isinstance(leaf, torch.Tensor) for leaf in tree_leaves(args)))


class _OpCosts(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops: list[OpCost] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        packet = func._overloadpacket
        if packet not in flop_registry:  # composite op (conv2d, linear, dropout, ...): record its parts instead
            with self:  # the mode is popped while its own handler runs, so re-enter it
                decomposed = func.decompose(*args, **kwargs)
            if decomposed is not NotImplemented:
                return decomposed
        out = func(*args, **kwargs)
        if _is_free(func, args):
            return out
        macs = flop_registry[packet](*args, **kwargs, out_val=out) // 2 if packet in flop_registry else 0
        tensors = [leaf for leaf in tree_leaves((args, kwargs, out)) if isinstance(leaf, torch.Tensor)]
        depthwise = packet is torch.ops.aten.convolution and args[8] > 1 and args[8] == args[0].shape[1]  # [8]: groups
        self.ops.append(OpCost(str(packet), macs, sum(t.numel() for t in tensors if t.is_floating_point()), depthwise))
        return out


def op_costs(model: nn.Module, x: torch.Tensor) -> list[OpCost]:
    """Kernels of one eager forward pass, minus free ops (see _is_free). No other fusion is modelled, so each
    elementwise op or norm costs a full memory pass."""
    with torch.inference_mode(), _OpCosts() as recorder:
        model.eval()(x)
    return recorder.ops


@dataclass(frozen=True)
class Device:
    """Roofline target: dense peak throughputs plus derating factors. Derates and overhead are uncalibrated guesses."""
    name: str
    tensor_macs: dict[str, float]  # precision -> tensor-core MAC/s
    simt_macs: dict[str, float]    # precision -> CUDA-core MAC/s (depthwise convs)
    bandwidth: float               # DRAM B/s
    compute_eff: float = 0.5       # attainable fraction of MAC peak
    bw_eff: float = 0.7            # attainable fraction of bandwidth
    overhead_s: float = 5e-6       # per-kernel launch / sync


# Orin Nano Super 8 GB (MAXN SUPER power mode): 8 Ampere SMs at 1.02 GHz. 67 sparse INT8 TOPS gives 16.7 T dense
# INT8 MAC/s; FP16 tensor rate is half that. CUDA cores: 1024 x 1.02 GHz x (2 for HFMA2 FP16, 4 for DP4A INT8).
# LPDDR5 bandwidth 102 GB/s.
ORIN_NANO_SUPER = Device("orin_nano_super", tensor_macs={"fp16": 8.4e12, "int8": 16.7e12},
                         simt_macs={"fp16": 2.1e12, "int8": 4.2e12}, bandwidth=102e9)
BYTES_PER_ELEM = {"fp16": 2, "int8": 1}


def roofline_ms(ops: Sequence[OpCost], device: Device = ORIN_NANO_SUPER, precision: str = "fp16") -> float:
    """Latency in ms: sum over kernels of max(MACs / derated peak, bytes / derated bandwidth) + launch overhead.

    For INT8 only MAC ops move 1 byte per element; the rest (norms, softmax, ...) stay FP16."""
    bandwidth, total_s = device.bandwidth * device.bw_eff, 0.0
    for op in ops:
        mac_rate = (device.simt_macs if op.depthwise else device.tensor_macs)[precision] * device.compute_eff
        elem_bytes = BYTES_PER_ELEM[precision] if op.macs else BYTES_PER_ELEM["fp16"]
        total_s += max(op.macs / mac_rate, op.float_elems * elem_bytes / bandwidth) + device.overhead_s
    return 1e3 * total_s


def cpu_name() -> str:
    """CPU model name, recorded because ort_ms is only meaningful for the CPU it was measured on."""
    try:
        with open("/proc/cpuinfo") as file:
            for line in file:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def export_onnx(model: nn.Module, x: torch.Tensor, path: str, opset: int = 18, dynamic_shapes=None,
                external_data: bool = True) -> str:
    """Exports FP32 ONNX via the dynamo exporter, fixed to x's shape unless dynamic_shapes is given.

    external_data=False embeds weights in the .onnx file (only possible below 2 GB)."""
    model = model.eval().to(memory_format=torch.contiguous_format)
    with torch.inference_mode(False):  # the exporter traces the model and needs non-inference tensors
        torch.onnx.export(model, (x.contiguous(),), path, dynamo=True, opset_version=opset, verbose=False,
                          dynamic_shapes=dynamic_shapes, external_data=external_data)
    return path


def ort_latency_ms(path: str, x: np.ndarray, threads: int = 1, warmup: int = 10,
                   iters: int = 100) -> tuple[float, float]:
    """(median, p95) ms per run of the ONNX model on ORT's CPU execution provider, run sequentially."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    feed = {session.get_inputs()[0].name: x}
    for _ in range(warmup):
        session.run(None, feed)
    times = []
    for _ in range(iters):
        start = time.perf_counter()
        session.run(None, feed)
        times.append(1e3 * (time.perf_counter() - start))
    return float(np.median(times)), float(np.percentile(times, 95))


def edge_metrics(model: nn.Module, in_chans: int, img_size: int, name: str = "model", onnx_dir: str | None = None,
                 threads: int = 1, warmup: int = 10, iters: int = 100) -> dict[str, float]:
    """analysis.EDGE_COLS row for model at bs1.

    Counts and roofline are CPU-independent; ort_* are for this CPU. onnx_dir keeps the .onnx file there (default:
    a temp dir). If export or ORT fails, latency is NaN and the error is logged."""
    model = model.cpu().eval()
    x = torch.randn(1, in_chans, img_size, img_size)
    ops = op_costs(model, x)
    row = dict(params_M=count_params(model) / 1e6, macs_G=count_macs(model, x) / 1e9,
               act_mem_MB=peak_act_bytes(model, x) / 2**20,
               orin_fp16_est_ms=roofline_ms(ops, precision="fp16"), orin_int8_est_ms=roofline_ms(ops, precision="int8"),
               ort_ms=float("nan"), ort_p95_ms=float("nan"))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(onnx_dir or tmp, f"{name}_{in_chans}ch_{img_size}px.onnx")
        try:
            export_onnx(model, x, path)
            row["ort_ms"], row["ort_p95_ms"] = ort_latency_ms(path, x.numpy(), threads, warmup, iters)
        except Exception as error:  # one failing arch must not kill the table
            log.warning("ONNX export/ORT failed (%s ch, %s px): %s: %s", in_chans, img_size, type(error).__name__, error)
    return row


def create_model(arch: str, in_chans: int, img_size: int, num_classes: int) -> nn.Module:
    """Random-init timm model. ViT-like archs are built for img_size (position-embedding size); others are size-agnostic."""
    kwargs = dict(pretrained=False, in_chans=in_chans, num_classes=num_classes)
    try:
        return timm.create_model(arch, img_size=img_size, **kwargs)
    except TypeError:  # arch has no img_size arg
        return timm.create_model(arch, **kwargs)


def bench_edge(backbones: Sequence[str] | None = None, in_chans: Sequence[int] = (3, 13),
               img_sizes: Sequence[int] = (224,), num_classes: int = 10, onnx_dir: str | None = None,
               **edge_kwargs) -> pd.DataFrame:
    """One row per (backbone, in_chans, img_size), with random init."""
    if onnx_dir:
        os.makedirs(onnx_dir, exist_ok=True)
    rows = []
    for backbone in backbones or BACKBONES:
        for chans in in_chans:
            for img_size in img_sizes:
                model = create_model(BACKBONES[backbone].arch, chans, img_size, num_classes)
                metrics = edge_metrics(model, chans, img_size, name=backbone, onnx_dir=onnx_dir, **edge_kwargs)
                rows.append(dict(backbone=backbone, in_chans=chans, img_size=img_size, **metrics,
                                 ort_threads=edge_kwargs.get("threads", 1), cpu=cpu_name()))
                log.info("%s %sch %spx: %s", backbone, chans, img_size, {k: round(v, 2) for k, v in metrics.items()})
                del model
                gc.collect()
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--backbones", nargs="+", choices=list(BACKBONES), default=list(BACKBONES))
    parser.add_argument("--in-chans", nargs="+", type=int, default=[3, 13])
    parser.add_argument("--img", nargs="+", type=int, default=[224])
    parser.add_argument("--threads", type=int, default=1, help="ORT intra-op threads (1 = edge-like, stable)")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--onnx-dir", help="keep exported .onnx here (default: temp, deleted)")
    args = parser.parse_args(argv)
    setup_logging()
    edge = bench_edge(args.backbones, args.in_chans, args.img, onnx_dir=args.onnx_dir, threads=args.threads,
                      warmup=args.warmup, iters=args.iters)
    edge.to_csv(args.out, index=False)
    print(edge.round(2).to_string(index=False))
    return edge


if __name__ == "__main__":
    main()
