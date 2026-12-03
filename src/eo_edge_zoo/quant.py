"""FT checkpoints -> ONNX FP32 -> INT8 (ORT static PTQ, QDQ) + test accuracy after quantization.

`python -m eo_edge_zoo.quant <out_dir>/ckpt` -> <out_dir>/quant.csv (row per checkpoint × calibration),
<out_dir>/onnx/<hash>_fp32.onnx + <hash>_int8_<method>_n<calib_n>.onnx.
ONNX graph = model only; input = models.prep output (bands, scale, resize, normalise stay outside, identical for both).
Calibration: seeded samples of the train split (test never seen). Resumable: (checkpoint, method, calib_n) with an
"ok" row skipped; failures retried.
"""
import argparse
import glob
import logging
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import setup_logging
from .checkpoint import Checkpoint, load_checkpoint
from .config import DEFAULT_TASK, RunConfig
from .data import Data
from .edge import cpu_name, export_onnx, ort_latency_ms
from .models import prep
from .results import append_csv
from .tasks import get_task

log = logging.getLogger("eo_edge_zoo.quant")  # not __name__: "__main__" under `python -m`
QUANT_COLS = ["config_hash", "task", "backbone", "init", "frac", "seed", "in_chans", "img_size", "calib_n",
              "calib_method", "top1_test_torch", "top1_test_fp32", "top1_test_int8", "int8_drop_pp", "int8_agree",
              "fp32_MB", "int8_MB", "ort_fp32_ms", "ort_int8_ms", "ort_threads", "cpu", "status"]
EVAL_BS = 64  # prepped float batch at 224 px, 13 bands: ~160 MB
RUN_KEY = ["config_hash", "calib_method", "calib_n"]  # one quantization of one checkpoint


def export_fp32(model: nn.Module, x_example: torch.Tensor, path: str) -> str:
    """FP32 ONNX with dynamic batch (example needs batch >= 2 for torch.export). -> path."""
    from torch.export import Dim

    x = x_example.expand(max(2, len(x_example)), *x_example.shape[1:])
    model = model.eval().to(memory_format=torch.contiguous_format)
    return export_onnx(model, x, path, dynamic_shapes=({0: Dim("batch")},), external_data=False)  # one file


class _CalibReader:
    """onnxruntime CalibrationDataReader over a float array, in batches."""

    def __init__(self, input_name: str, calib: np.ndarray, batch_size: int):
        self.batches: Iterator[dict] = ({input_name: calib[i:i + batch_size]} for i in range(0, len(calib), batch_size))

    def get_next(self) -> dict | None:
        return next(self.batches, None)


def quantize_int8(fp32_path: str, int8_path: str, calib: np.ndarray, method: str = "minmax",
                  batch_size: int = 16) -> str:
    """Static PTQ: QDQ, per-channel symmetric int8 weights, symmetric int8 activations (TensorRT-compatible). -> path."""
    import onnx
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    methods = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
               "entropy": CalibrationMethod.Entropy}
    source = int8_path + ".pre.onnx"
    try:
        quant_pre_process(fp32_path, source)  # shape inference + graph cleanup, recommended before PTQ
    except Exception as error:  # optional step; quantize the raw export instead
        log.warning("quant_pre_process failed (%s): quantizing raw export", error)
        source = fp32_path
    input_name = onnx.load(source, load_external_data=False).graph.input[0].name
    try:
        quantize_static(source, int8_path, _CalibReader(input_name, calib.astype(np.float32), batch_size),
                        quant_format=QuantFormat.QDQ, per_channel=True, weight_type=QuantType.QInt8,
                        activation_type=QuantType.QInt8, calibrate_method=methods[method],
                        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True})
    finally:
        if source != fp32_path and os.path.exists(source):
            os.remove(source)
    return int8_path


def _session(path: str, threads: int = 0):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads  # 0 = ORT default (all cores)
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def predict(path: str, batches: np.ndarray | Iterable[np.ndarray], batch_size: int = EVAL_BS) -> np.ndarray:
    """Argmax class per sample of prepped float input: array (N, C, H, W) or iterable of batches (bounded memory)."""
    if isinstance(batches, np.ndarray):
        array = batches
        batches = (array[i:i + batch_size] for i in range(0, len(array), batch_size))
    session = _session(path)
    name = session.get_inputs()[0].name
    return np.concatenate([session.run(None, {name: np.ascontiguousarray(batch, np.float32)})[0].argmax(1)
                           for batch in batches])


def calib_idx(data: Data, n: int, seed: int = 0) -> torch.Tensor:
    """n seeded random train indices (capped at train size). Train only: test never seen by calibration."""
    num_train = len(data["train"][1])
    return torch.randperm(num_train, generator=torch.Generator().manual_seed(seed))[:min(n, num_train)]


def _prepped(x_int16: torch.Tensor, ckpt: Checkpoint) -> Iterator[np.ndarray]:
    """int16 DN -> ONNX input batches (same prep as training eval); lazy: one batch in memory at a time."""
    for i in range(0, len(x_int16), EVAL_BS):
        with torch.no_grad():
            yield prep(x_int16[i:i + EVAL_BS], ckpt.spec, False, ckpt.recipe["img_size"]).contiguous().cpu().numpy()


def _mb(path: str) -> float:
    return os.path.getsize(path) / 2**20


def quant_checkpoint(path: str, data_for: Callable[[str], Data], onnx_dir: str, calib_n: int = 256,
                     method: str = "minmax", threads: int = 1, latency_iters: int = 50) -> dict[str, Any]:
    """One checkpoint -> QUANT_COLS row. data_for(task name) -> Data. A failing stage (load included) ->
    status "<stage> failed: ...", later columns NaN; never raises."""
    row = dict.fromkeys(QUANT_COLS, float("nan")) | dict(
        config_hash=os.path.basename(path).removesuffix(".pt"), calib_n=calib_n, calib_method=method,
        ort_threads=threads, cpu=cpu_name())
    stage = "load"
    try:
        ckpt = load_checkpoint(path)
        run, task = ckpt.recipe, get_task(ckpt.recipe.get("task", DEFAULT_TASK))
        row.update(config_hash=ckpt.config_hash, task=task.name, backbone=run["backbone"], init=run["init"],
                   frac=run["frac"], seed=run["seed"], in_chans=len(ckpt.spec.idx), img_size=run["img_size"],
                   top1_test_torch=ckpt.metrics["top1_test"])
        data = data_for(task.name)
        os.makedirs(onnx_dir, exist_ok=True)
        fp32_path = os.path.join(onnx_dir, f"{ckpt.config_hash}_fp32.onnx")
        int8_path = os.path.join(onnx_dir, f"{ckpt.config_hash}_int8_{method}_n{calib_n}.onnx")
        x_test, y_test = data["test"]
        stage = "prep"
        x_one = next(_prepped(x_test[:1], ckpt))
        calib = np.concatenate(list(_prepped(data["train"][0][calib_idx(data, calib_n, seed=run["seed"])], ckpt)))
        stage = "export"
        export_fp32(ckpt.model, torch.from_numpy(x_one), fp32_path)
        stage = "fp32 eval"
        preds_fp32 = predict(fp32_path, _prepped(x_test, ckpt))
        row.update(top1_test_fp32=task.score(torch.from_numpy(preds_fp32), y_test), fp32_MB=_mb(fp32_path))
        stage = "quantize"
        quantize_int8(fp32_path, int8_path, calib, method)
        del calib
        stage = "int8 eval"
        preds_int8 = predict(int8_path, _prepped(x_test, ckpt))
        top1_int8 = task.score(torch.from_numpy(preds_int8), y_test)
        row.update(top1_test_int8=top1_int8, int8_drop_pp=100 * (row["top1_test_fp32"] - top1_int8),
                   int8_agree=float((preds_int8 == preds_fp32).mean()), int8_MB=_mb(int8_path))
        stage = "latency"
        warmup = min(10, latency_iters)
        row["ort_fp32_ms"] = ort_latency_ms(fp32_path, x_one, threads, warmup, latency_iters)[0]
        row["ort_int8_ms"] = ort_latency_ms(int8_path, x_one, threads, warmup, latency_iters)[0]
        row["status"] = "ok"
    except Exception as error:
        message = str(error).strip().splitlines()[0][:300] if str(error).strip() else ""
        row["status"] = f"{stage} failed: {type(error).__name__}: {message}"
        log.warning("%s: %s", os.path.basename(path), row["status"])
    return row


def read_quant(path: str) -> pd.DataFrame | None:
    """quant.csv, last row per (checkpoint, calib method, calib_n) (retries append). config_hash read as str."""
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path, dtype={"config_hash": str, "calib_method": str})
    return df.drop_duplicates(RUN_KEY, keep="last").reset_index(drop=True)


def quantize_all(ckpt_dir: str, out: str | None = None, data: Mapping[str, Data] | None = None,
                 onnx_dir: str | None = None, calib_n: int = 256, method: str = "minmax", **kwargs) -> pd.DataFrame:
    """Every <ckpt_dir>/*.pt without an "ok" row for (method, calib_n) -> appended row. data: {task: Data}
    (else task.load per task, once). -> read_quant(out)."""
    out = out or os.path.join(os.path.dirname(os.path.abspath(ckpt_dir)), "quant.csv")
    onnx_dir = onnx_dir or os.path.join(os.path.dirname(os.path.abspath(out)), "onnx")
    previous = read_quant(out)
    done = set() if previous is None else set(
        previous.loc[(previous.status == "ok") & (previous.calib_method == method) & (previous.calib_n == calib_n),
                     "config_hash"])
    paths = sorted(glob.glob(os.path.join(ckpt_dir, "*.pt")))
    todo = [path for path in paths if os.path.basename(path).removesuffix(".pt") not in done]
    log.info("%d checkpoints, %d to do (%s, calib_n=%d) -> %s", len(paths), len(todo), method, calib_n, out)
    datasets: dict[str, Data] = dict(data or {})

    def data_for(task: str) -> Data:
        if task not in datasets:
            if data is not None:
                raise KeyError(f"no data passed for task {task!r}")
            datasets[task] = get_task(task).load(RunConfig(task=task).data_root)
        return datasets[task]
    for number, path in enumerate(todo, 1):
        row = quant_checkpoint(path, data_for, onnx_dir, calib_n=calib_n, method=method, **kwargs)
        append_csv(out, pd.DataFrame([row]).reindex(columns=QUANT_COLS))
        log.info("[%d/%d] %s %s seed=%s: fp32 %.4f -> int8 %.4f (%s)", number, len(todo), row["backbone"],
                 row["init"], row["seed"], row["top1_test_fp32"], row["top1_test_int8"], row["status"])
    return read_quant(out)


def main(argv: Sequence[str] | None = None, data: Mapping[str, Data] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ckpt_dir", help="dir of <hash>.pt checkpoints (save_ckpt=true runs)")
    parser.add_argument("--out", help="CSV (default: <ckpt_dir>/../quant.csv)")
    parser.add_argument("--onnx-dir", help="ONNX files (default: onnx/ next to --out)")
    parser.add_argument("--calib-n", type=int, default=256, help="train samples for calibration")
    parser.add_argument("--method", choices=["minmax", "percentile", "entropy"], default="minmax")
    parser.add_argument("--threads", type=int, default=1, help="ORT intra-op threads for latency")
    parser.add_argument("--latency-iters", type=int, default=50)
    args = parser.parse_args(argv)
    setup_logging()
    return quantize_all(args.ckpt_dir, args.out, data, args.onnx_dir, calib_n=args.calib_n, method=args.method,
                        threads=args.threads, latency_iters=args.latency_iters)


if __name__ == "__main__":
    main()
