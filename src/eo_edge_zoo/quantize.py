"""Exports FT checkpoints to FP32 ONNX, quantizes them to INT8 and measures val/test accuracy after quantization.

INT8 uses ONNX Runtime static PTQ in QDQ format, with symmetric INT8 weights (per channel) and activations, the scheme
TensorRT accepts. One quantization is a checkpoint plus a QuantConfig: calibration method (minmax, percentile, entropy),
which op types get quantized, the number and draw of calibration images, and how many of the most damaged layers stay
in float.
`python -m eo_edge_zoo.quantize <out_dir>/ckpt` writes <out_dir>/quant.csv (one row per checkpoint and QuantConfig) and
<out_dir>/onnx/<hash>_fp32.onnx + <hash>_int8_<QuantConfig.name>.onnx.
The ONNX graph holds the model only; its input is models.preprocess output, so band selection, scaling, resize and
normalisation stay outside and are identical for FP32 and INT8. Calibration uses seeded train samples, and val/test are
never seen by it. The FP32 export and its val/test predictions are cached next to the ONNX files, so further
quantizations of a checkpoint only quantize and score the INT8 model. Resumable: a (checkpoint, QuantConfig) with an
"ok" row is skipped; failed ones are retried.

Optional engine "modelopt" (`--engine modelopt`, needs nvidia-modelopt): instead of ONNX Runtime PTQ on the
FP32 export, NVIDIA ModelOpt's auto_quantize picks per layer between INT8 (symmetric per-channel weights, per-tensor
inputs, max calibration) and float, under an effective-bits budget over the weights (8: every layer INT8, 16: none),
ranking layers by a gradient-based sensitivity score on the calibration images. BatchNorm is folded into the
preceding conv first, so weight scales see the deployed weights. The Q/DQ model is exported to ONNX for TensorRT's
explicit quantization (INT8 + FP16 fallback, which Jetson Orin supports; it has no FP8) and scored like the ORT one.
"""
import argparse
import functools
import glob
import logging
import math
import os
import shutil
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import setup_logging
from .checkpoint import Checkpoint, load_checkpoint
from .config import DEFAULT_TASK, RunConfig
from .data import Data
from .edge_metrics import cpu_name, export_onnx, ort_latency_ms
from .models import preprocess
from .results import append_csv
from .tasks import get_task

log = logging.getLogger("eo_edge_zoo.quantize")  # not __name__: "__main__" under `python -m`
QUANT_COLS = ["config_hash", "task", "backbone", "init", "frac", "seed", "in_chans", "img_size", "quant_config",
              "quant_engine", "effective_bits", "calib_method", "calib_percentile", "quant_ops", "calib_n", "calib_seed", "exclude_k", "excluded_nodes",
              "top1_test_torch", "top1_val_fp32", "top1_val_int8", "top1_test_fp32", "top1_test_int8", "int8_drop_pp",
              "int8_agree", "fp32_MB", "int8_MB", "ort_fp32_ms", "ort_int8_ms", "ort_threads", "cpu", "ort_device", "calib_batch", "status"]
STR_COLS = ["config_hash", "quant_config", "quant_engine", "calib_method", "quant_ops", "excluded_nodes",
            "ort_device"]
EVAL_BS = 64  # a prepped float batch at 224 px with 13 bands is ~160 MB
RUN_KEY = ["config_hash", "quant_config"]  # one quantization of one checkpoint
METHODS = ("minmax", "percentile", "entropy")
ENGINES = ("ort", "modelopt")  # ONNX Runtime static PTQ (default) or ModelOpt auto_quantize mixed INT8/float
DEFAULT_EFFECTIVE_BITS = 8.5  # modelopt: ~94% of weight bits in INT8, the most sensitive rest in float
OP_SETS: dict[str, list[str] | None] = {"all": None,  # None: every op ONNX Runtime can quantize
                                        "compute": ["Conv", "MatMul", "Gemm"]}  # what TensorRT runs in INT8
DEFAULT_PERCENTILE = 99.999  # ONNX Runtime's default for the percentile method
DEVICES = ("cpu", "cuda")  # where ORT runs calibration, SQNR and val/test scoring; latency is always CPU
CALIB_BS = 16  # calibration images per ORT run; all their intermediate tensors are held at once
SENSITIVITY_N = 16  # calibration images used to measure per-layer SQNR (all intermediate tensors are fetched)


@dataclass(frozen=True)
class QuantConfig:
    """How one INT8 model is made from an FP32 one.

    calib_seed=None draws the calibration images with the checkpoint's training seed (the behaviour before the
    quantization ablation), so a different draw per checkpoint. exclude_k > 0 measures the SQNR of every quantized
    activation tensor of the exclude_k=0 model and keeps the ops reading the exclude_k worst tensors in float.

    engine="modelopt" searches the float layers itself under effective_bits (default DEFAULT_EFFECTIVE_BITS); it
    calibrates with max (method "minmax") and quantizes conv/linear inputs and weights only, so ops becomes
    "compute", and it takes no exclude_k.
    """
    method: str = "minmax"
    percentile: float | None = None  # percentile method only; None means DEFAULT_PERCENTILE
    ops: str = "all"
    calib_n: int = 256
    calib_seed: int | None = 0
    exclude_k: int = 0
    engine: str = "ort"
    effective_bits: float | None = None  # modelopt only

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method {self.method!r} not in {METHODS}")
        if self.ops not in OP_SETS:
            raise ValueError(f"ops {self.ops!r} not in {list(OP_SETS)}")
        if self.method == "percentile":
            object.__setattr__(self, "percentile", float(self.percentile or DEFAULT_PERCENTILE))
        elif self.percentile is not None:
            raise ValueError(f"percentile is only used by the percentile method, not {self.method!r}")
        if self.calib_n < 1 or self.exclude_k < 0:
            raise ValueError(f"need calib_n >= 1 and exclude_k >= 0, got {self.calib_n}, {self.exclude_k}")
        if self.engine not in ENGINES:
            raise ValueError(f"engine {self.engine!r} not in {ENGINES}")
        if self.engine == "ort":
            if self.effective_bits is not None:
                raise ValueError("effective_bits is only used by the modelopt engine")
            return
        if self.method != "minmax" or self.exclude_k:
            raise ValueError(f"the modelopt engine calibrates with minmax and takes no exclude_k, got {self.method!r}, "
                             f"exclude_k={self.exclude_k}")
        bits = float(DEFAULT_EFFECTIVE_BITS if self.effective_bits is None else self.effective_bits)
        if not 8 <= bits <= 16:
            raise ValueError(f"effective_bits must be in [8, 16] (INT8 vs float counted as 16), got {bits}")
        object.__setattr__(self, "effective_bits", bits)
        object.__setattr__(self, "ops", "compute")

    @classmethod
    def from_calib(cls, calib: str, **kwargs) -> "QuantConfig":
        """From a calibration label: "minmax", "entropy", "percentile" or "p<value>", e.g. "p99.99"."""
        if calib.startswith("p") and calib != "percentile":
            return cls("percentile", float(calib[1:]), **kwargs)
        return cls(calib, **kwargs)

    @property
    def calib(self) -> str:
        """Calibration label: method name, or "p<percentile>" for the percentile method."""
        return f"p{self.percentile:g}" if self.method == "percentile" else self.method

    @property
    def op_types(self) -> list[str] | None:
        return OP_SETS[self.ops]

    @property
    def name(self) -> str:
        """Unique id, used in file names and as quant.csv's quant_config."""
        seed = "ckpt" if self.calib_seed is None else self.calib_seed
        if self.engine == "modelopt":
            return f"mtq_b{self.effective_bits:g}_n{self.calib_n}_s{seed}"
        return f"{self.calib}_{self.ops}_n{self.calib_n}_s{seed}_k{self.exclude_k}"

    def columns(self) -> dict[str, Any]:
        """This config as quant.csv columns."""
        nan = float("nan")
        return dict(quant_config=self.name, calib_method=self.method, quant_ops=self.ops, calib_n=self.calib_n,
                    calib_percentile=nan if self.percentile is None else self.percentile,
                    calib_seed=nan if self.calib_seed is None else self.calib_seed, exclude_k=self.exclude_k,
                    quant_engine=self.engine, effective_bits=nan if self.effective_bits is None else self.effective_bits)

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "QuantConfig":
        """Inverse of columns() (missing values as in rows written before these columns existed)."""
        def given(key):
            value = row.get(key)
            return None if value is None or (isinstance(value, float) and math.isnan(value)) else value
        bits = given("effective_bits")
        return cls(row["calib_method"], given("calib_percentile"), given("quant_ops") or "all", int(row["calib_n"]),
                   None if given("calib_seed") is None else int(row["calib_seed"]), int(given("exclude_k") or 0),
                   given("quant_engine") or "ort", None if bits is None else float(bits))


def ort_providers(device: str = "cpu") -> list:
    """ORT execution providers for device. cuda turns TF32 off, so FP32 math matches the CPU up to float rounding.
    Raises if CUDA was asked for but onnxruntime-gpu is missing, since ORT would otherwise fall back to CPU silently."""
    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
    if device == "cpu":
        return ["CPUExecutionProvider"]
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("device cuda needs onnxruntime-gpu: CUDAExecutionProvider is not available")
    providers = [("CUDAExecutionProvider", {"use_tf32": 0}), "CPUExecutionProvider"]
    _check_cuda_loads(tuple(map(str, providers)))
    return providers


@functools.cache
def _check_cuda_loads(_key: tuple[str, ...]) -> None:
    """Loads the CUDA and cuDNN libraries that pip installed (onnxruntime-gpu[cuda,cudnn]) and checks that a session
    really runs on CUDA. A listed CUDAExecutionProvider whose libraries are missing only logs an error and runs on CPU."""
    import onnx
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):  # ORT >= 1.21
        ort.preload_dlls()
    graph = onnx.helper.make_graph([onnx.helper.make_node("Identity", ["x"], ["y"])], "probe",
                                   [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1])],
                                   [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1])])
    probe = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    session = ort.InferenceSession(probe.SerializeToString(),
                                   providers=[("CUDAExecutionProvider", {"use_tf32": 0}), "CPUExecutionProvider"])
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(f"onnxruntime-gpu {ort.__version__} could not load its CUDA/cuDNN libraries (see the ORT "
                           "error above); install them with: pip install 'onnxruntime-gpu[cuda,cudnn]'")


def export_fp32(model: nn.Module, x_example: torch.Tensor, path: str) -> str:
    """Exports FP32 ONNX with a dynamic batch dim and returns path. The example is expanded to batch 2, since
    torch.export specializes a batch of 1 to a constant."""
    from torch.export import Dim

    x = x_example.expand(max(2, len(x_example)), *x_example.shape[1:])
    model = model.eval().to(memory_format=torch.contiguous_format)
    return export_onnx(model, x, path, dynamic_shapes=({0: Dim("batch")},), external_data=False)  # single file


class _CalibReader:
    """onnxruntime CalibrationDataReader over a float array, in batches. __len__ and set_range (in batches) let
    quantize_static collect one stride of batches at a time."""

    def __init__(self, input_name: str, calib: np.ndarray, batch_size: int):
        self.input_name = input_name
        self.batches = [calib[start:start + batch_size] for start in range(0, len(calib), batch_size)]
        self.set_range(0, len(self.batches))

    def __len__(self) -> int:
        return len(self.batches)

    def set_range(self, start_index: int, end_index: int) -> None:
        self._next: Iterator[np.ndarray] = iter(self.batches[start_index:end_index])

    def get_next(self) -> dict | None:
        batch = next(self._next, None)
        return None if batch is None else {self.input_name: batch}


def quantize_int8(fp32_path: str, int8_path: str, calib: np.ndarray, method: str = "minmax",
                  batch_size: int = CALIB_BS, percentile: float | None = None, op_types: Sequence[str] | None = None,
                  nodes_to_exclude: Sequence[str] = (), device: str = "cpu") -> str:
    """Static PTQ to int8_path (returned): QDQ, per-channel symmetric INT8 weights and symmetric INT8 activations,
    the scheme TensorRT accepts.

    op_types: only the inputs of these op types are quantized (None: inputs and outputs of all ops that ONNX Runtime
    supports). nodes_to_exclude: names of nodes that stay in float, as in the model after quant_pre_process (which
    keeps the export's names). batch_size: calibration images per ORT run. For minmax it changes nothing; percentile
    and entropy histograms are merged per batch, so their ranges can shift slightly with it. device: where the
    calibration forward passes run.
    """
    import onnx
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    methods = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
               "entropy": CalibrationMethod.Entropy}
    # CalibTensorRangeSymmetric: the percentile method then clips |x|, matching the symmetric INT8 range.
    # CalibStridedMinMax (despite its name, used by every method): collect one reader batch (batch_size images) of
    # intermediate tensors at a time. The entropy and percentile calibrators otherwise keep the activations of all
    # calibration images in memory (~100 MB per image for ConvNeXt-T at 224 px) before building their histograms.
    extra = {"ActivationSymmetric": True, "WeightSymmetric": True, "CalibTensorRangeSymmetric": True,
             "CalibStridedMinMax": 1}
    if method == "percentile":
        extra["CalibPercentile"] = percentile or DEFAULT_PERCENTILE
    if op_types:
        # Q/DQ only on the inputs of these ops, not on their outputs (TensorRT's placement), so the norm, activation
        # or residual add that follows reads float values.
        extra["OpTypesToExcludeOutputQuantization"] = list(op_types)
    source = int8_path + ".pre.onnx"
    try:
        quant_pre_process(fp32_path, source)  # shape inference and graph cleanup, recommended before PTQ
    except Exception as error:  # optional step, so fall back to quantizing the raw export
        log.warning("quant_pre_process failed (%s): quantizing raw export", error)
        source = fp32_path
    input_name = onnx.load(source, load_external_data=False).graph.input[0].name
    try:
        quantize_static(source, int8_path, _CalibReader(input_name, calib.astype(np.float32), batch_size),
                        quant_format=QuantFormat.QDQ, per_channel=True, weight_type=QuantType.QInt8,
                        activation_type=QuantType.QInt8, calibrate_method=methods[method],
                        op_types_to_quantize=list(op_types) if op_types else None,
                        nodes_to_exclude=list(nodes_to_exclude) or None, extra_options=extra,
                        calibration_providers=ort_providers(device))
    finally:
        if source != fp32_path and os.path.exists(source):
            os.remove(source)
    return int8_path


def fold_batchnorm(model: nn.Module) -> nn.Module:
    """Copy of model in eval mode with every Conv -> BatchNorm pair folded into the conv (torch.fx), as TensorRT does
    at build time, so INT8 weight scales are computed on the deployed weights. Unchanged copy if the model has no
    BatchNorm or does not trace."""
    import copy

    from torch.fx.experimental.optimization import fuse

    model = copy.deepcopy(model).eval()
    if not any(isinstance(module, nn.modules.batchnorm._BatchNorm) for module in model.modules()):
        return model
    try:
        return fuse(model)
    except Exception as error:  # fx cannot trace data-dependent control flow
        log.warning("BatchNorm not folded, model does not trace (%s): weight scales see unfolded weights", error)
        return model


def quantize_modelopt(model: nn.Module, calib: np.ndarray, labels: torch.Tensor, int8_path: str,
                      effective_bits: float = DEFAULT_EFFECTIVE_BITS, batch_size: int = 16) -> list[str]:
    """Mixed INT8/float PTQ with ModelOpt auto_quantize, exported as QDQ ONNX to int8_path (dynamic batch). Returns
    the names of the conv/linear layers the search left in float.

    The candidate format is INT8_DEFAULT_CFG (symmetric per-channel INT8 weights, per-tensor INT8 inputs, max
    calibration), plus float, which auto_quantize always adds. Sensitivity is the gradient-based score with the
    cross-entropy of labels, over the calibration images; layers are kept in float, most sensitive first, until the
    weights average effective_bits (float counted as 16). Runs on CUDA when available; the model itself is not
    changed."""
    import modelopt.torch.quantization as mtq

    device = "cuda" if torch.cuda.is_available() else "cpu"
    qmodel = fold_batchnorm(model).float().to(device)
    x, y = torch.from_numpy(np.ascontiguousarray(calib, np.float32)), labels.long()
    batches = [(x[start:start + batch_size], y[start:start + batch_size]) for start in range(0, len(x), batch_size)]
    with torch.inference_mode(False), torch.enable_grad():  # sensitivity scores need gradients
        qmodel, _ = mtq.auto_quantize(
            qmodel, constraints={"effective_bits": effective_bits}, quantization_formats=[mtq.INT8_DEFAULT_CFG],
            data_loader=batches, forward_step=lambda m, batch: m(batch[0].to(device)),
            loss_func=lambda out, batch: nn.functional.cross_entropy(out, batch[1].to(device)),
            num_calib_steps=len(batches), num_score_steps=len(batches))
    float_layers = [name for name, module in qmodel.named_modules()
                    if hasattr(module, "weight_quantizer") and not module.weight_quantizer.is_enabled]
    qmodel = qmodel.cpu().eval()
    example = x[:2].contiguous()  # batch 2: a batch of 1 can be specialized to a constant
    with torch.inference_mode(False), torch.no_grad():
        # TorchScript exporter: ModelOpt's quantizers register symbolics for it (QuantizeLinear/DequantizeLinear)
        torch.onnx.export(qmodel, (example,), int8_path, dynamo=False, opset_version=17, input_names=["x"],
                          output_names=["logits"], dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}})
    return float_layers


def activation_sqnr(int8_path: str, x: np.ndarray, batch_size: int = 4, device: str = "cpu") -> pd.DataFrame:
    """SQNR in dB of every quantized activation tensor of a QDQ model on inputs x, lowest (most damaged) first.

    Signal = the float tensor entering QuantizeLinear, noise = that tensor minus its DequantizeLinear output, so each
    value is the error added by quantizing that one tensor, not the error accumulated from earlier layers. Columns:
    tensor, sqnr_db, position (index of the QuantizeLinear node in the graph, roughly the depth), consumers
    (";"-joined names of the nodes reading the dequantized tensor), consumer_ops, producer (name of the node writing
    the tensor, "" for the graph input) and producer_op.
    """
    import onnx
    import onnxruntime as ort

    model = onnx.load(int8_path)
    graph = model.graph
    constants = {init.name for init in graph.initializer} | {
        name for node in graph.node if node.op_type == "Constant" for name in node.output}
    readers, producer = defaultdict(list), {}
    for node in graph.node:
        for name in node.input:
            readers[name].append(node)
        for name in node.output:
            producer[name] = node
    qdq_ops = ("QuantizeLinear", "DequantizeLinear")
    tensors = []
    for position, node in enumerate(graph.node):
        if node.op_type != "QuantizeLinear" or node.input[0] in constants:
            continue  # weights are stored already quantized, so a QuantizeLinear reads an activation
        dequantizers = [reader for reader in readers[node.output[0]] if reader.op_type == "DequantizeLinear"]
        if not dequantizers:
            continue
        users = {user.name: user.op_type for dq in dequantizers for user in readers[dq.output[0]]
                 if user.op_type not in qdq_ops}
        source = producer.get(node.input[0])
        tensors.append(dict(tensor=node.input[0], dequantized=dequantizers[0].output[0], position=position,
                            consumers=";".join(users), consumer_ops=";".join(dict.fromkeys(users.values())),
                            producer=source.name if source is not None else "",
                            producer_op=source.op_type if source is not None else ""))
    input_name = graph.input[0].name
    present = {output.name for output in graph.output} | {input_name}
    for name in dict.fromkeys(name for t in tensors for name in (t["tensor"], t["dequantized"])):
        if name not in present:
            graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # keep every Q/DQ pair as it is
    session = ort.InferenceSession(model.SerializeToString(), opts, providers=ort_providers(device))
    fetch = [output.name for output in session.get_outputs()]
    signal, noise = defaultdict(float), defaultdict(float)
    for start in range(0, len(x), batch_size):
        batch = np.ascontiguousarray(x[start:start + batch_size], np.float32)
        values = dict(zip(fetch, session.run(fetch, {input_name: batch}), strict=True)) | {input_name: batch}
        for t in tensors:
            original = values[t["tensor"]].astype(np.float64)
            signal[t["tensor"]] += float(np.square(original).sum())
            noise[t["tensor"]] += float(np.square(original - values[t["dequantized"]]).sum())
    for t in tensors:
        noise_power = noise[t["tensor"]]
        t["sqnr_db"] = 10 * math.log10(signal[t["tensor"]] / noise_power) if noise_power > 0 else math.inf
    columns = ["tensor", "sqnr_db", "position", "consumers", "consumer_ops", "producer", "producer_op"]
    return pd.DataFrame(tensors, columns=[*columns, "dequantized"])[columns].sort_values("sqnr_db", kind="stable")


def worst_nodes(sqnr: pd.DataFrame, k: int, producers: bool = False) -> list[str]:
    """Names of the nodes to keep in float so that the k lowest-SQNR tensors of activation_sqnr() stay float: the
    nodes reading them, plus with producers=True the nodes writing them. ONNX Runtime also quantizes the output of a
    quantized op unless its op type is in OpTypesToExcludeOutputQuantization, so producers are needed for ops="all"
    but not for ops="compute"."""
    rows = sqnr[sqnr.consumers.fillna("") != ""].head(k)
    names = [name for consumers in rows.consumers for name in consumers.split(";")]
    if producers:
        names += [name for name in rows.producer.fillna("") if name]
    return list(dict.fromkeys(names))


def _session(path: str, threads: int = 0, device: str = "cpu"):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads  # 0 means ORT default (all cores)
    return ort.InferenceSession(path, opts, providers=ort_providers(device))


def predict(path: str, batches: np.ndarray | Iterable[np.ndarray], batch_size: int = EVAL_BS,
            device: str = "cpu") -> np.ndarray:
    """Argmax class per sample of prepped float input, given as an (N, C, H, W) array or an iterable of batches
    (keeps memory bounded). On cuda, ORT runs a QDQ model's Q/DQ ops and float compute instead of the CPU's fused
    INT8 kernels, so INT8 predictions can differ from the CPU ones in a few rounding-borderline samples."""
    if isinstance(batches, np.ndarray):
        array = batches
        batches = (array[start:start + batch_size] for start in range(0, len(array), batch_size))
    session = _session(path, device=device)
    input_name = session.get_inputs()[0].name
    return np.concatenate([session.run(None, {input_name: np.ascontiguousarray(batch, np.float32)})[0].argmax(1)
                           for batch in batches])


def calib_idx(data: Data, n: int, seed: int = 0) -> torch.Tensor:
    """n seeded random train indices (capped at train size). Train only, so calibration never sees val or test data.
    The same seed gives nested draws: the first 256 of n=1024 are the n=256 draw."""
    num_train = len(data["train"][1])
    return torch.randperm(num_train, generator=torch.Generator().manual_seed(seed))[:min(n, num_train)]


def _prepped(x_int16: torch.Tensor, ckpt: Checkpoint) -> Iterator[np.ndarray]:
    """Lazily turns int16 DNs into ONNX input batches, with the same preprocessing as training eval."""
    for i in range(0, len(x_int16), EVAL_BS):
        with torch.no_grad():
            yield preprocess(x_int16[i:i + EVAL_BS], ckpt.spec, False, ckpt.recipe["img_size"]).contiguous().cpu().numpy()


def _file_mb(path: str) -> float:
    return os.path.getsize(path) / 2**20


def _fp32_predictions(fp32_path: str, data: Data, ckpt: Checkpoint, device: str = "cpu") -> dict[str, np.ndarray]:
    """FP32 val and test predictions, cached in <fp32 path>_preds.npz (deleted with the export when it fails)."""
    cache = fp32_path.removesuffix(".onnx") + "_preds.npz"
    if os.path.isfile(cache):
        with np.load(cache) as saved:
            preds = {split: saved[split] for split in saved.files}
        if all(split in preds and len(preds[split]) == len(data[split][1]) for split in ("val", "test")):
            return preds
    preds = {split: predict(fp32_path, _prepped(data[split][0], ckpt), device=device) for split in ("val", "test")}
    np.savez(cache, **preds)
    return preds


def _int8_path(onnx_dir: str, config_hash: str, qcfg: QuantConfig) -> str:
    return os.path.join(onnx_dir, f"{config_hash}_int8_{qcfg.name}.onnx")


def quant_checkpoint(path: str, data_for: Callable[[str], Data], onnx_dir: str, qcfg: QuantConfig = QuantConfig(),
                     threads: int = 1, latency_iters: int = 50, sensitivity_n: int = SENSITIVITY_N,
                     device: str = "cpu", calib_batch: int = CALIB_BS) -> dict[str, Any]:
    """QUANT_COLS row for one checkpoint and QuantConfig; data_for maps a task name to its Data.

    device: where ORT runs calibration, SQNR and val/test scoring (latency is always CPU). calib_batch: calibration
    images per ORT run (ort engine only).

    With qcfg.exclude_k > 0, the exclude_k=0 model is reused (or made), its per-tensor SQNR on the first
    sensitivity_n calibration images is saved to <int8 path>_sqnr.csv, and the ops reading the exclude_k worst tensors
    stay in float. Never raises: a failing stage (load included) sets status "<stage> failed: ..." and leaves later
    columns NaN."""
    row = dict.fromkeys(QUANT_COLS, float("nan")) | qcfg.columns() | dict(
        config_hash=os.path.basename(path).removesuffix(".pt"), ort_threads=threads, cpu=cpu_name(), ort_device=device,
        calib_batch=calib_batch)
    stage, fp32_path = "load", None
    try:
        ckpt = load_checkpoint(path)
        recipe, task = ckpt.recipe, get_task(ckpt.recipe.get("task", DEFAULT_TASK))
        row.update(config_hash=ckpt.config_hash, task=task.name, backbone=recipe["backbone"], init=recipe["init"],
                   frac=recipe["frac"], seed=recipe["seed"], in_chans=len(ckpt.spec.idx), img_size=recipe["img_size"],
                   top1_test_torch=ckpt.metrics["top1_test"])
        data = data_for(task.name)
        os.makedirs(onnx_dir, exist_ok=True)
        fp32_path = os.path.join(onnx_dir, f"{ckpt.config_hash}_fp32.onnx")
        int8_path = _int8_path(onnx_dir, ckpt.config_hash, qcfg)
        stage = "prep"
        x_single = next(_prepped(data["test"][0][:1], ckpt))  # batch of 1: export example and latency input
        calib_seed = recipe["seed"] if qcfg.calib_seed is None else qcfg.calib_seed
        calib = np.concatenate(list(_prepped(data["train"][0][calib_idx(data, qcfg.calib_n, calib_seed)], ckpt)))
        stage = "export"
        if not os.path.isfile(fp32_path):
            export_fp32(ckpt.model, torch.from_numpy(x_single), fp32_path)
        stage = "fp32 eval"
        preds_fp32 = _fp32_predictions(fp32_path, data, ckpt, device)
        row.update(top1_val_fp32=task.score(torch.from_numpy(preds_fp32["val"]), data["val"][1]),
                   top1_test_fp32=task.score(torch.from_numpy(preds_fp32["test"]), data["test"][1]),
                   fp32_MB=_file_mb(fp32_path))
        stage = "quantize"
        exclude: list[str] = []
        if qcfg.engine == "modelopt":
            labels = data["train"][1][calib_idx(data, qcfg.calib_n, calib_seed)]
            row["excluded_nodes"] = ";".join(quantize_modelopt(ckpt.model, calib, labels, int8_path,
                                                               qcfg.effective_bits))
        elif qcfg.exclude_k:
            plain_path = _int8_path(onnx_dir, ckpt.config_hash, replace(qcfg, exclude_k=0))
            if not os.path.isfile(plain_path):
                quantize_int8(fp32_path, plain_path, calib, qcfg.method, calib_batch, percentile=qcfg.percentile,
                              op_types=qcfg.op_types, device=device)
            stage = "sensitivity"
            sqnr = activation_sqnr(plain_path, calib[:sensitivity_n], device=device)
            sqnr.to_csv(plain_path.removesuffix(".onnx") + "_sqnr.csv", index=False)
            exclude = worst_nodes(sqnr, qcfg.exclude_k, producers=qcfg.op_types is None)
            row["excluded_nodes"] = ";".join(exclude)
            stage = "quantize"
        if qcfg.engine == "ort":
            quantize_int8(fp32_path, int8_path, calib, qcfg.method, calib_batch, percentile=qcfg.percentile,
                          op_types=qcfg.op_types, nodes_to_exclude=exclude, device=device)
        del calib
        stage = "int8 eval"
        preds_int8 = {split: predict(int8_path, _prepped(data[split][0], ckpt), device=device)
                      for split in ("val", "test")}
        scores = {split: task.score(torch.from_numpy(preds), data[split][1]) for split, preds in preds_int8.items()}
        row.update(top1_val_int8=scores["val"], top1_test_int8=scores["test"],
                   int8_drop_pp=100 * (row["top1_test_fp32"] - scores["test"]),
                   int8_agree=float((preds_int8["test"] == preds_fp32["test"]).mean()), int8_MB=_file_mb(int8_path))
        stage = "latency"
        if latency_iters:
            warmup = min(10, latency_iters)
            row["ort_fp32_ms"] = ort_latency_ms(fp32_path, x_single, threads, warmup, latency_iters)[0]
            row["ort_int8_ms"] = ort_latency_ms(int8_path, x_single, threads, warmup, latency_iters)[0]
        row["status"] = "ok"
    except Exception as error:
        message = str(error).strip().splitlines()[0][:300] if str(error).strip() else ""  # first line keeps CSV tidy
        row["status"] = f"{stage} failed: {type(error).__name__}: {message}"
        log.warning("%s %s: %s", os.path.basename(path), qcfg.name, row["status"])
        if stage in ("export", "fp32 eval") and fp32_path:  # a broken export would otherwise be reused forever
            for stale in (fp32_path, fp32_path.removesuffix(".onnx") + "_preds.npz"):
                if os.path.isfile(stale):
                    os.remove(stale)
    return row


def _read_raw(path: str) -> pd.DataFrame:
    """Every row of a quant.csv, in QUANT_COLS. Rows written before the QuantConfig columns existed get the values
    they were made with: all ops, no excluded layers, calibration draw tied to the checkpoint seed."""
    df = pd.read_csv(path, dtype={col: str for col in STR_COLS})
    if "quant_ops" not in df:
        df["quant_ops"] = "all"
        df["calib_seed"] = float("nan")
        df["exclude_k"] = 0
        df["calib_percentile"] = np.where(df.calib_method == "percentile", DEFAULT_PERCENTILE, np.nan)
    if "quant_engine" not in df:
        df["quant_engine"] = "ort"
        df["effective_bits"] = np.nan
    if "ort_device" not in df:  # everything ran on CPU, calibrating 16 images per run
        df["ort_device"] = "cpu"
        df["calib_batch"] = 16
    if "quant_config" not in df or df.quant_config.isna().any():
        df["quant_config"] = [QuantConfig.from_row(row).name for row in df.to_dict("records")]
    return df.reindex(columns=QUANT_COLS)


def read_quant(path: str) -> pd.DataFrame | None:
    """quant.csv, keeping the last row per RUN_KEY since retries append. config_hash is read as str (it may look
    numeric)."""
    if not os.path.isfile(path):
        return None
    return _read_raw(path).drop_duplicates(RUN_KEY, keep="last").reset_index(drop=True)


def _migrate(path: str) -> None:
    """Rewrites a quant.csv with an older header in QUANT_COLS, so new rows can be appended to it. The original is
    kept as <path>.bak."""
    if os.path.isfile(path) and list(pd.read_csv(path, nrows=0).columns) != QUANT_COLS:
        migrated = _read_raw(path)
        shutil.copyfile(path, path + ".bak")
        migrated.to_csv(path, index=False)
        log.warning("%s: old columns, rewritten in the current schema (original kept as .bak)", path)


def default_out(ckpt_dir: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(ckpt_dir)), "quant.csv")


def quantize_jobs(jobs: Sequence[tuple[str, QuantConfig]], out: str, data: Mapping[str, Data] | None = None,
                  onnx_dir: str | None = None, **kwargs) -> pd.DataFrame | None:
    """Appends a row to out for every (checkpoint path, QuantConfig) without an "ok" row; returns read_quant(out).

    data maps task name to Data; if None, each task's data is loaded once on first use. kwargs go to
    quant_checkpoint."""
    onnx_dir = onnx_dir or os.path.join(os.path.dirname(os.path.abspath(out)), "onnx")
    _migrate(out)
    previous = read_quant(out)
    done = set() if previous is None else set(
        map(tuple, previous.loc[previous.status == "ok", RUN_KEY].values.tolist()))
    todo = [(path, qcfg) for path, qcfg in jobs
            if (os.path.basename(path).removesuffix(".pt"), qcfg.name) not in done]
    device = kwargs.get("device", "cpu")
    ort_providers(device)  # fail here, not once per job, if the device is unavailable
    if previous is not None and todo and (previous.ort_device.fillna("cpu") != device).any():
        log.warning("%s has rows from another ORT device than %s: INT8 scores across devices can differ slightly",
                    out, device)
    log.info("%d quantizations, %d to do -> %s (ORT on %s)", len(jobs), len(todo), out, device)
    datasets: dict[str, Data] = dict(data or {})

    def data_for(task: str) -> Data:
        if task not in datasets:
            if data is not None:
                raise KeyError(f"no data passed for task {task!r}")
            datasets[task] = get_task(task).load(RunConfig(task=task).data_root)
        return datasets[task]
    for number, (path, qcfg) in enumerate(todo, 1):
        log.info("[%d/%d] %s %s ...", number, len(todo), os.path.basename(path), qcfg.name)
        row = quant_checkpoint(path, data_for, onnx_dir, qcfg, **kwargs)
        append_csv(out, pd.DataFrame([row]).reindex(columns=QUANT_COLS))
        log.info("[%d/%d] %s %s seed=%s %s: test fp32 %.4f -> int8 %.4f (%s)", number, len(todo), row["backbone"],
                 row["init"], row["seed"], qcfg.name, row["top1_test_fp32"], row["top1_test_int8"], row["status"])
    return read_quant(out)


def checkpoints(ckpt_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(ckpt_dir, "*.pt")))


def quantize_all(ckpt_dir: str, out: str | None = None, data: Mapping[str, Data] | None = None,
                 onnx_dir: str | None = None, qcfg: QuantConfig = QuantConfig(), **kwargs) -> pd.DataFrame | None:
    """quantize_jobs for every <ckpt_dir>/*.pt with one QuantConfig; out defaults to <ckpt_dir>/../quant.csv."""
    return quantize_jobs([(path, qcfg) for path in checkpoints(ckpt_dir)], out or default_out(ckpt_dir), data,
                         onnx_dir, **kwargs)


def main(argv: Sequence[str] | None = None, data: Mapping[str, Data] | None = None) -> pd.DataFrame | None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ckpt_dir", help="dir of <hash>.pt checkpoints (save_ckpt=true runs)")
    parser.add_argument("--out", help="CSV (default: <ckpt_dir>/../quant.csv)")
    parser.add_argument("--onnx-dir", help="ONNX files (default: onnx/ next to --out)")
    parser.add_argument("--method", choices=METHODS, default="minmax")
    parser.add_argument("--percentile", type=float, help=f"percentile method only (default {DEFAULT_PERCENTILE})")
    parser.add_argument("--ops", choices=list(OP_SETS), default="all",
                        help="all: every op ORT can quantize; compute: Conv, MatMul and Gemm only")
    parser.add_argument("--calib-n", type=int, default=256, help="train samples for calibration")
    parser.add_argument("--calib-seed", default="0", help="seed of the calibration draw, or 'ckpt' for the "
                                                          "checkpoint's training seed")
    parser.add_argument("--exclude-k", type=int, default=0, help="keep the ops reading the k lowest-SQNR "
                                                                 "activation tensors in float")
    parser.add_argument("--engine", choices=ENGINES, default="ort",
                        help="ort: ONNX Runtime static PTQ (default); modelopt: ModelOpt auto_quantize picks INT8 or "
                             "float per layer (needs nvidia-modelopt; --method minmax, no --exclude-k)")
    parser.add_argument("--effective-bits", type=float, help="modelopt only: average weight bits, 8 (all INT8) to "
                                                             f"16 (all float), default {DEFAULT_EFFECTIVE_BITS}")
    parser.add_argument("--threads", type=int, default=1, help="ORT intra-op threads for latency")
    parser.add_argument("--latency-iters", type=int, default=50, help="0 skips the latency measurement")
    parser.add_argument("--device", choices=DEVICES, default="cpu",
                        help="where ORT runs calibration, SQNR and scoring (cuda needs onnxruntime-gpu)")
    parser.add_argument("--calib-batch", type=int, default=CALIB_BS, help="calibration images per ORT run")
    args = parser.parse_args(argv)
    setup_logging()
    qcfg = QuantConfig(args.method, args.percentile, args.ops, args.calib_n,
                       None if args.calib_seed == "ckpt" else int(args.calib_seed), args.exclude_k, args.engine,
                       args.effective_bits)
    return quantize_all(args.ckpt_dir, args.out, data, args.onnx_dir, qcfg, threads=args.threads,
                        latency_iters=args.latency_iters, device=args.device, calib_batch=args.calib_batch)


if __name__ == "__main__":
    main()
