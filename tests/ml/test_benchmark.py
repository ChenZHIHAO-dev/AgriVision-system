"""Synthetic images/checkpoints only; never benchmark a real experiment here."""
import csv
import json

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from ml.agrivision_ml import benchmark as bench, inference


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Linear(2, 2)

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    bundle, root = tmp_path / "bundle", tmp_path / "images"
    bundle.mkdir()
    root.mkdir()
    metadata = {"architecture": "mobilenet_v3_small", "version": "synthetic",
                "input_size": 64, "crop": "radish", "labels": ["healthy", "radish_spot"],
                "label_names": {"healthy": "Healthy", "radish_spot": "Spot"},
                "resize": "letterbox", "development_only": True, "validated": False}
    (bundle / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    torch.manual_seed(19)
    torch.save(TinyClassifier().state_dict(), bundle / "weights.pt")
    monkeypatch.setattr(inference, "build_model", lambda *args, **kwargs: TinyClassifier())
    rows = []
    for index, (split, label) in enumerate((split, label) for split in ("train", "val") for label in metadata["labels"]):
        path = root / f"{split}-{label}.png"
        Image.new("RGB", (32, 48), (40 + index * 40, 180 - index * 20, 80)).save(path)
        rows.append({"path": path.name, "label": label, "group": str(index), "sha256": bench.digest(path), "split": split})
    rows.append({"path": "protected-do-not-open.png", "label": "healthy", "group": "final", "sha256": "f" * 64, "split": "test"})
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return bundle, root, manifest, rows


def test_cpu_benchmark_preserves_bundle_and_records_identity_and_native_memory(fixture):
    bundle, root, manifest, rows = fixture
    before = bench.bundle_identity(bundle)
    result = bench.benchmark(bundle, root, manifest, split="train", threads=2, repeats=3, warmup=1)
    assert result["threads"] == 2 and result["device"] == "cpu" and result["repeats"] == 3
    assert result["images"] == 2 and len(result["samples_ms"]) == 3
    assert result["latency_ms"]["p95"] >= result["latency_ms"]["p50"] >= 0
    assert result["memory_after_measured"]["peak_rss_bytes"] > 0
    assert result["bundle_identity"] == before == bench.bundle_identity(bundle)
    assert result["input_identity"]["rows"] == rows[:2]
    assert not (bundle / "benchmark-cpu.json").exists() and not result["includes_ood"]


def test_selection_never_opens_test_and_refuses_drift_or_escape(fixture):
    bundle, root, manifest, rows = fixture
    with pytest.raises(ValueError, match="never test"):
        bench.select_images(root, manifest, ["healthy"], split="test")
    (root / rows[0]["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        bench.select_images(root, manifest, ["healthy"], split="train")
    rows[0]["path"] = "../outside.png"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="escapes"):
        bench.select_images(root, manifest, ["healthy"], split="train")


@pytest.mark.parametrize("key,value", [("repeats", 0), ("warmup", -1), ("threads", True)])
def test_invalid_benchmark_counts_fail_before_loading_model(fixture, key, value):
    bundle, root, manifest, _ = fixture
    with pytest.raises(ValueError):
        bench.benchmark(bundle, root, manifest, **{key: value})


def test_organ_packages_are_not_silently_pruned(fixture, tmp_path):
    bundle, root, manifest, _ = fixture
    path = bundle / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["organ_head"] = {}
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="organ_head"):
        bench.benchmark(bundle, root, manifest)
    with pytest.raises(ValueError, match="organ/crop"):
        bench.compare_onnx(bundle, root, manifest, tmp_path / "export")


def test_cli_requires_explicit_split_and_independent_output():
    arguments = ["--bundle", "bundle", "--data-root", "images", "--manifest", "manifest.csv"]
    with pytest.raises(SystemExit):
        bench.parser().parse_args(arguments)
    parsed = bench.parser().parse_args(arguments + ["--split", "train", "--output", "report"])
    assert parsed.threads == 2 and parsed.split == "train"


def test_onnx_cpu_qdq_roundtrip_uses_only_train_for_calibration_and_val_for_metrics(fixture, tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    bundle, root, manifest, rows = fixture
    before = bench.bundle_identity(bundle)
    output = tmp_path / "onnx"
    result = bench.compare_onnx(bundle, root, manifest, output, threads=2, warmup=1, repeats=3,
                                calibration_images_per_class=1)
    assert result["fp32_parity"]["passed"]
    assert result["input_identity"]["calibration_rows"] == rows[:2]
    assert result["input_identity"]["evaluation_rows"] == rows[2:4]
    assert result["graphs"]["qdq_int8"]["operators"]["QuantizeLinear"] > 0
    assert result["graphs"]["qdq_int8"]["operators"]["DequantizeLinear"] > 0
    assert result["includes_ood"] is False and result["deployment_authorized"] is False
    assert result["distillation_performed"] is False and result["includes_organ"] is False
    assert set(result["val_classification"]) == {"pytorch_fp32", "onnx_fp32", "onnx_qdq_int8"}
    assert result["threads"] == 2 and result["inter_op_threads"] == 1
    assert result["execution_provider"] == "CPUExecutionProvider"
    assert result["bundle_identity"] == before == bench.bundle_identity(bundle)
    with np.load(output / "val_logits.npz", allow_pickle=False) as values:
        assert values["targets"].shape == (2,) and np.isfinite(values["onnx_qdq_int8"]).all()
    with pytest.raises(FileExistsError):
        bench.compare_onnx(bundle, root, manifest, output, repeats=1, warmup=0)
