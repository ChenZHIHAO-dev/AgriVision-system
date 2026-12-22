"""Resident classifier CPU cost; separate from HTTP, model quality and cloud cost."""
import argparse
from collections import Counter
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import torch

from PIL import Image

from .inference import Predictor
from .preprocessing.image_sources import ImageSourceReader
from .preprocessing.images import decode_rgb
from .train import read_manifest


ROOT = Path(__file__).resolve().parents[2]
MIB = 1024 ** 2


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def process_memory():
    """OS current-process RSS/peak; the peak includes earlier process activity."""
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                )
            ]
        kernel, psapi = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        current, peak, source = counters.WorkingSetSize, counters.PeakWorkingSetSize, "GetProcessMemoryInfo"
    elif Path("/proc/self/status").is_file():
        values = {}
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                key, value, _unit = line.split()
                values[key] = int(value) * 1024
        current, peak, source = values["VmRSS:"], values["VmHWM:"], "/proc/self/status"
    else:
        import resource
        current = None
        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = int(raw if sys.platform == "darwin" else raw * 1024)
        source = "getrusage; current RSS unavailable"
    return {"rss_bytes": current, "peak_rss_bytes": peak, "counter_source": source,
            "peak_scope": "OS process lifetime including imports/model loading/earlier work"}


def _derived(row):
    """A row read from an archive member or with a crop box goes through the shared image source reader."""
    return bool(row.get("archive") or row.get("crop_box"))


def _check_image(reader, row):
    """Check one selected image against the manifest without decoding pixels."""
    if _derived(row):
        # The reader checks the member length, CRC and the original image SHA256; the crop box
        # is checked against the real frame when the image is read.
        reader.read_bytes(row)
        return
    root = reader.root
    path = (root / row["path"]).resolve()
    if Path(row["path"]).is_absolute() or not path.is_relative_to(root):
        raise ValueError("Benchmark image escapes dataset root")
    if digest(path) != row["sha256"]:
        raise ValueError("Benchmark image SHA256 differs from manifest")


def select_images(data_root, manifest, labels, *, split, images_per_class=2):
    """Select deterministically and check hashes without opening image pixels."""
    if split not in {"train", "val"}:
        raise ValueError("Performance/quantization inputs must explicitly use train or val, never test")
    if (isinstance(images_per_class, bool) or not isinstance(images_per_class, int)
            or images_per_class < 0):
        raise ValueError("images_per_class must be a nonnegative integer (0 = all)")
    rows = [row for row in read_manifest(Path(manifest)) if row["split"] == split]
    selected = []
    for label in labels:
        matching = [row for row in rows if row["label"] == label]
        selected.extend(matching[:images_per_class] if images_per_class else matching)
    if not selected:
        raise ValueError("No supported photos in selected split")
    with ImageSourceReader(data_root) as reader:
        for row in selected:
            _check_image(reader, row)
    return selected


def bundle_identity(bundle):
    bundle = Path(bundle).resolve()
    metadata = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
    files = {name: digest(bundle / name) for name in ("weights.pt", "metadata.json")}
    config = metadata.get("ood") or {}
    if config.get("index_file"):
        path = (bundle / config["index_file"]).resolve()
        if not path.is_relative_to(bundle):
            raise ValueError("OOD index escapes model bundle")
        files[config["index_file"]] = digest(path)
    return {"path": str(bundle), "files_sha256": files,
            "development_only": metadata.get("development_only", False),
            "validated": metadata.get("validated", False)}


def source_identity():
    paths = [__file__, *[Path(__file__).with_name(name) for name in
                        ("__init__.py", "inference.py", "model.py", "augmentation.py", "ood.py", "organ.py", "train.py")],
             Path(__file__).parent / "preprocessing/images.py"]
    return {"git_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "files_sha256": {Path(path).resolve().relative_to(ROOT).as_posix(): digest(path) for path in paths}}


def environment():
    packages = {}
    for name in ("torch", "torchvision", "numpy", "Pillow", "onnx", "onnxruntime", "timm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "python_executable": sys.executable,
            "platform": platform.platform(), "processor": platform.processor(), "pid": os.getpid(),
            "packages": packages}


def _counts(threads, repeats, warmup):
    if (any(isinstance(value, bool) or not isinstance(value, int) for value in (repeats, warmup, threads))
            or repeats < 1 or warmup < 0 or threads < 1):
        raise ValueError("repeats/threads must be positive integers; warmup must be nonnegative")


def time_predictions(predict, selected, *, warmup, repeats):
    _counts(1, repeats, warmup)
    if not selected:
        raise ValueError("No selected benchmark inputs")
    for index in range(warmup):
        predict(selected[index % len(selected)])
    memory_after_warmup = process_memory()
    durations = []
    for index in range(repeats):
        started = perf_counter()
        predict(selected[index % len(selected)])
        durations.append((perf_counter() - started) * 1000)
    return {"latency_ms": {"median": float(np.median(durations)), "p50": float(np.median(durations)),
                           "p95": float(np.percentile(durations, 95)),
                           "minimum": min(durations), "maximum": max(durations)},
            "samples_ms": durations, "memory_after_warmup": memory_after_warmup,
            "memory_after_measured": process_memory()}


def benchmark(bundle, data_root, manifest, *, device="cpu", threads=2, repeats=80, warmup=8,
              split="train", images_per_class=2):
    """Warm serial decode/preprocess/predict cost, never a quality estimate.

    Use a fresh CLI process for an independent OS lifetime peak. Callers that
    reuse this function receive the actual inter-op thread count in the report.
    """
    _counts(threads, repeats, warmup)
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    torch.set_num_threads(threads)
    bundle, data_root, manifest = Path(bundle).resolve(), Path(data_root).resolve(), Path(manifest).resolve()
    identity = bundle_identity(bundle)
    source = source_identity()
    metadata = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("organ_head") is not None:
        raise ValueError("This benchmark supports disease-only outputs; organ_head needs a separate dual-output benchmark")
    selected = select_images(data_root, manifest, metadata["labels"], split=split, images_per_class=images_per_class)
    manifest_sha = digest(manifest)
    memory_before = process_memory()
    started = perf_counter()
    predictor = Predictor(bundle, device)
    # Include OOD index/cold setup in loading, not measured warm calls.
    include_ood = predictor.metadata.get("ood") is not None
    if include_ood:
        predictor._ood_runtime = predictor._load_ood()
    load_seconds = perf_counter() - started
    memory_after_load = process_memory()

    # Archive members and cropped rows are read and cropped inside the timed call through the
    # same reader training uses, so the measurement keeps the decode/crop cost of the real input.
    with ImageSourceReader(data_root) as reader:
        def predict(row):
            item = reader.image(row) if _derived(row) else data_root / row["path"]
            try:
                result = (predictor.predict_with_ood if include_ood else predictor.predict)(item)
            finally:
                if isinstance(item, Image.Image):
                    item.close()
            if predictor.device.type == "cuda":
                torch.cuda.synchronize(predictor.device)
            return result

        timings = time_predictions(predict, selected, warmup=warmup, repeats=repeats)
        if bundle_identity(bundle) != identity or digest(manifest) != manifest_sha or source_identity() != source:
            raise ValueError("Bundle, source or manifest changed during benchmark")
        for row in selected:
            _check_image(reader, row)
    return {
        "architecture": predictor.metadata["architecture"], "input_size": predictor.metadata["input_size"],
        "model_version": predictor.metadata["version"],
        "parameters": sum(parameter.numel() for parameter in predictor.model.parameters()),
        "device": str(predictor.device), "threads": threads, "inter_op_threads": torch.get_num_interop_threads(),
        "platform": platform.platform(), "processor": platform.processor(), "torch": torch.__version__,
        "load_seconds": load_seconds, "images": len(selected), "warmup": warmup, "repeats": repeats,
        **timings, "memory_before": memory_before, "memory_after_load": memory_after_load,
        "peak_rss_mb": timings["memory_after_measured"]["peak_rss_bytes"] / MIB,
        "bundle_identity": identity, "source_identity": source, "environment": environment(),
        "input_identity": {"data_root": str(data_root), "manifest": str(manifest), "manifest_sha256": manifest_sha,
                           "split": split, "selection": "label order then manifest order", "rows": selected},
        "includes_ood": include_ood,
        "scope": "warm serial decode + preprocessing + network + candidate formatting + configured OOD; excludes HTTP and model loading; local machine, not cloud latency or quality",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _session_options(ort, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


def _checked_tensor(predictor, root, row):
    path = (root / row["path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Quantization image escapes dataset root")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != row["sha256"]:
        raise ValueError("Quantization image SHA256 changed")
    with decode_rgb(content) as image:
        return predictor.transform(image).unsqueeze(0)


def _onnx_graph(path, onnx):
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    return {"sha256": digest(path), "bytes": path.stat().st_size,
            "operators": dict(Counter(node.op_type for node in graph.graph.node)),
            "initializer_types": dict(Counter(onnx.TensorProto.DataType.Name(value.data_type)
                                               for value in graph.graph.initializer)),
            "opsets": {value.domain or "ai.onnx": value.version for value in graph.opset_import},
            "inputs": [value.name for value in graph.graph.input],
            "outputs": [value.name for value in graph.graph.output]}


@torch.inference_mode()
def compare_onnx(bundle, data_root, manifest, output, *, threads=2, repeats=80, warmup=8,
                 calibration_images_per_class=8, val_images_per_class=0, fp32_atol=2e-4, fp32_rtol=2e-4):
    """Optional CPU FP32/QDQ comparison; train calibrates, val only measures.

    Requires independent approval of the exact bundle, manifests and resource
    scope before real data use. No test images, metadata changes, deployment,
    distillation, organ pruning, or implicit weight downloads are performed.
    """
    _counts(threads, repeats, warmup)
    if (type(calibration_images_per_class) is not int or calibration_images_per_class < 1
            or not np.isfinite(fp32_atol) or fp32_atol <= 0
            or not np.isfinite(fp32_rtol) or fp32_rtol <= 0):
        raise ValueError("Calibration count and FP32 parity tolerances must be positive")
    bundle, root, manifest, output = map(lambda path: Path(path).resolve(), (bundle, data_root, manifest, output))
    if output.is_relative_to(bundle):
        raise ValueError("ONNX output must not be inside the model bundle")
    metadata = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("organ_head") is not None or metadata.get("task") == "crop_identification":
        raise ValueError("ONNX comparison currently supports disease-only packages, not organ/crop heads")
    identity, source, manifest_sha = bundle_identity(bundle), source_identity(), digest(manifest)
    train = select_images(root, manifest, metadata["labels"], split="train",
                          images_per_class=calibration_images_per_class)
    val = select_images(root, manifest, metadata["labels"], split="val", images_per_class=val_images_per_class)
    timing_rows = select_images(root, manifest, metadata["labels"], split="val", images_per_class=2)
    # Optional imports do not affect ordinary PyTorch inference/dependencies.
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.calibrate import MinMaxCalibrater, save_tensors_data
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from .linear_probe import prediction_metrics

    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(threads)
    predictor = Predictor(bundle, "cpu")
    memory_before = process_memory()
    fp32_path, int8_path = output / "model.fp32.onnx", output / "model.qdq.onnx"
    dummy = torch.zeros(1, 3, metadata["input_size"], metadata["input_size"])
    torch.onnx.export(predictor.model, dummy, str(fp32_path), input_names=["images"], output_names=["logits"],
                      opset_version=17, dynamo=False, external_data=False)
    fp32_graph = _onnx_graph(fp32_path, onnx)
    options = _session_options(ort, threads)
    float_session = ort.InferenceSession(str(fp32_path), sess_options=options, providers=["CPUExecutionProvider"])
    if float_session.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("ONNX benchmark must use the CPU provider only")
    float_logits, torch_logits = [], []
    for row in val:
        tensor = _checked_tensor(predictor, root, row)
        torch_logits.append(predictor.model(tensor).cpu().numpy()[0])
        float_logits.append(float_session.run(["logits"], {"images": tensor.numpy()})[0][0])
    torch_logits, float_logits = np.asarray(torch_logits), np.asarray(float_logits)
    if (not np.isfinite(torch_logits).all() or not np.isfinite(float_logits).all()
            or not np.allclose(torch_logits, float_logits, atol=fp32_atol, rtol=fp32_rtol)):
        raise ValueError("ONNX FP32 export failed PyTorch parity on val; INT8 calibration was not run")

    class TrainReader(CalibrationDataReader):
        def __init__(self, rows):
            self.rows = iter(rows)

        def get_next(self):
            row = next(self.rows, None)
            return None if row is None else {"images": _checked_tensor(predictor, root, row).numpy()}

    cache = output / "calibration.json"
    operators = ["Conv", "Gemm", "MatMul"]
    with tempfile.TemporaryDirectory(prefix="onnx-calibration-", dir=output) as temporary:
        temporary = Path(temporary)
        prepared = temporary / "prepared.onnx"
        quant_pre_process(fp32_path, prepared, skip_optimization=True, skip_symbolic_shape=True)
        # ORT's public MinMax calibrator otherwise creates a full-machine
        # thread pool. Use its augmented graph with our explicit CPU options.
        calibrator = MinMaxCalibrater(prepared, op_types_to_calibrate=operators,
                                     augmented_model_path=str(temporary / "augmented.onnx"),
                                     symmetric=True)
        calibrator.augment_graph()
        calibration_options = _session_options(ort, threads)
        calibration_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        calibrator.infer_session = ort.InferenceSession(calibrator.augmented_model_path,
                                                       sess_options=calibration_options,
                                                       providers=["CPUExecutionProvider"])
        # Merge each sample's min/max immediately, bounding stored activation
        # outputs without relying on ORT's discard-only intermediate limit.
        for row in train:
            calibrator.collect_data(TrainReader([row]))
        save_tensors_data(calibrator.compute_data(), cache)
        calibrator.infer_session = None
        quantize_static(prepared, int8_path, calibration_cache_path=cache,
                        quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        per_channel=True, calibrate_method=CalibrationMethod.MinMax,
                        op_types_to_quantize=operators, extra_options={"ActivationSymmetric": True})
    int8_graph = _onnx_graph(int8_path, onnx)
    if not all(int8_graph["operators"].get(name, 0) for name in ("QuantizeLinear", "DequantizeLinear")):
        raise ValueError("INT8 graph has no QDQ operators")
    quant_session = ort.InferenceSession(str(int8_path), sess_options=options, providers=["CPUExecutionProvider"])
    quant_logits = np.asarray([quant_session.run(["logits"], {
        "images": _checked_tensor(predictor, root, row).numpy()})[0][0] for row in val])
    if not np.isfinite(quant_logits).all() or quant_logits.shape != torch_logits.shape:
        raise ValueError("Invalid INT8 classification outputs")
    truth = np.asarray([metadata["labels"].index(row["label"]) for row in val])
    metrics = {name: prediction_metrics(truth, logits.argmax(1), len(metadata["labels"])) for name, logits in
               (("pytorch_fp32", torch_logits), ("onnx_fp32", float_logits), ("onnx_qdq_int8", quant_logits))}
    timings = {}
    for name, session in (("onnx_fp32", float_session), ("onnx_qdq_int8", quant_session)):
        def predict(row):
            logits = session.run(["logits"], {"images": _checked_tensor(predictor, root, row).numpy()})[0]
            return predictor._candidates(torch.from_numpy(logits))
        timings[name] = time_predictions(predict, timing_rows, warmup=warmup, repeats=repeats)
    if bundle_identity(bundle) != identity or digest(manifest) != manifest_sha or source_identity() != source:
        raise ValueError("Bundle, source or manifest changed during ONNX comparison")
    with (output / "val_logits.npz").open("xb") as stream:
        np.savez_compressed(stream, targets=truth, pytorch=torch_logits, onnx_fp32=float_logits,
                            onnx_qdq_int8=quant_logits)
    result = {
        "bundle_identity": identity, "source_identity": source, "environment": environment(),
        "input_identity": {"manifest": str(manifest), "manifest_sha256": manifest_sha, "data_root": str(root),
                           "calibration_split": "train", "calibration_rows": train,
                           "evaluation_split": "val", "evaluation_rows": val, "timing_rows": timing_rows},
        "threads": threads, "inter_op_threads": 1, "execution_provider": "CPUExecutionProvider",
        "graphs": {"fp32": fp32_graph, "qdq_int8": int8_graph},
        "quantization": {"format": "QDQ", "activation_type": "QInt8", "weight_type": "QInt8",
                         "per_channel": True, "method": "MinMax", "calibration_sha256": digest(cache),
                         "operator_types": operators, "preprocess_optimization": False},
        "fp32_parity": {"max_abs_logit_error": float(np.abs(float_logits - torch_logits).max()),
                        "atol": fp32_atol, "rtol": fp32_rtol, "passed": True},
        "val_classification": metrics,
        "int8_comparison": {"max_abs_logit_error": float(np.abs(quant_logits - float_logits).max()),
                            "prediction_agreement": float(np.mean(quant_logits.argmax(1) == float_logits.argmax(1))),
                            "macro_f1_delta": metrics["onnx_qdq_int8"]["macro_f1"] - metrics["onnx_fp32"]["macro_f1"]},
        "timings": timings, "memory_before_export": memory_before, "memory_after_all": process_memory(),
        "memory_scope": "Combined process lifetime includes PyTorch, export, calibration and both ORT sessions; not isolated ORT deployment RSS",
        "timing_scope": "serial verified read/decode + shared preprocessing + ONNX network + candidate formatting; excludes OOD/HTTP/loading",
        "preprocessing": {"source": "Predictor.transform + decode_rgb", "input_size": metadata["input_size"],
                          "resize": metadata.get("resize", "stretch")},
        "includes_ood": False, "bundle_has_ood": metadata.get("ood") is not None,
        "includes_organ": False, "deployment_authorized": False, "distillation_performed": False,
        "gate_status": "comparison_only_requires_separate_quality_and_ood_acceptance",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--bundle", type=Path, required=True)
    result.add_argument("--data-root", type=Path, required=True)
    result.add_argument("--manifest", type=Path, required=True)
    result.add_argument("--split", choices=["train", "val"], required=True)
    result.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    result.add_argument("--threads", type=int, default=2)
    result.add_argument("--repeats", type=int, default=80)
    result.add_argument("--warmup", type=int, default=8)
    result.add_argument("--images-per-class", type=int, default=2)
    result.add_argument("--onnx-qdq", action="store_true", help="Also export/compare disease-only FP32 and train-calibrated QDQ on val")
    result.add_argument("--calibration-images-per-class", type=int, default=8)
    result.add_argument("--val-images-per-class", type=int, default=0, help="0 evaluates every supported val row")
    result.add_argument("--output", type=Path, required=True, help="New output directory outside the model bundle")
    return result


def main(argv=None):
    arguments = parser().parse_args(argv)
    output, bundle = arguments.output.resolve(), arguments.bundle.resolve()
    if output.is_relative_to(bundle):
        raise ValueError("Benchmark output must not be inside the model bundle")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_interop_threads(1)
    kwargs = vars(arguments).copy()
    kwargs.pop("output")
    for key in ("onnx_qdq", "calibration_images_per_class", "val_images_per_class"):
        kwargs.pop(key)
    try:
        result = benchmark(**kwargs)
        if arguments.onnx_qdq:
            if arguments.device != "cpu":
                raise ValueError("ONNX comparison requires --device cpu")
            comparison = compare_onnx(arguments.bundle, arguments.data_root, arguments.manifest, output / "onnx",
                                      threads=arguments.threads, repeats=arguments.repeats, warmup=arguments.warmup,
                                      calibration_images_per_class=arguments.calibration_images_per_class,
                                      val_images_per_class=arguments.val_images_per_class)
            result["onnx_comparison"] = {"result": str(output / "onnx/result.json"), "gate_status": comparison["gate_status"]}
        (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except Exception as error:
        (output / "failure.json").write_text(json.dumps({"error": f"{type(error).__name__}: {error}"}, ensure_ascii=False) + "\n", encoding="utf-8")
        raise
    print(json.dumps({key: value for key, value in result.items() if key not in {"samples_ms", "input_identity"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
