from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from ml.agrivision_ml.detection import (
    DetectorPredictor, build_detector, detection_result, valid_detection_metadata,
    require_detection_metrics, export_detection_preview,
)


def detector_metadata():
    return {"task": "disease_detection", "crop": "carrot",
            "architecture": "fasterrcnn_mobilenet_v3_large_320_fpn",
            "labels": ["carrot_alternaria_leaf_blight"],
            "label_names": {"carrot_alternaria_leaf_blight": "胡萝卜链格孢叶枯病"},
            "input_size": 64, "version": "detector-unit", "threshold": .8,
            "validated": False, "development_ready": True, "development_only": False,
            "detector": {"min_size": 64, "max_size": 128, "nms_iou_threshold": .5,
                         "max_detections": 50, "box_format": "normalized_xyxy",
                         "normalization": "frozen_batch_norm"}}


def test_single_foreground_detector_is_distinct_from_a_one_class_classifier():
    metadata = detector_metadata()
    assert valid_detection_metadata(metadata)
    for key, value in [("task", "crop_identification"), ("labels", ["healthy"]),
                       ("labels", ["carrot_other"]), ("labels", ["radish_downy_mildew"]),
                       ("threshold", float("nan"))]:
        assert not valid_detection_metadata({**metadata, key: value})
    bad = deepcopy(metadata); bad["detector"]["normalization"] = "batch_norm"
    assert not valid_detection_metadata(bad)


def test_actual_boxes_are_clipped_normalized_and_never_complemented_with_healthy():
    metadata = detector_metadata()
    result = detection_result({"boxes": [[-5, 10, 220, 90], [30, 20, 40, 50], [0, 0, 20, 20]],
                               "labels": [1, 1, 1], "scores": [.95, .9, .2]}, metadata, 200, 100)
    assert result["detections"][0]["box"] == [0., .1, 1., .9]
    assert len(result["detections"]) == 2
    assert result["candidates"] == [{"id": "carrot_alternaria_leaf_blight", "name": "胡萝卜链格孢叶枯病", "score": .95}]
    empty = detection_result({"boxes": [], "labels": [], "scores": []}, metadata, 200, 100)
    assert empty["detections"] == empty["candidates"] == []
    assert empty["prediction_type"] == "lesion_detection"


@pytest.mark.parametrize("output", [
    {"boxes": [[0, 0, 1, 1]], "labels": [0], "scores": [.9]},
    {"boxes": [[0, 0, 1, 1]], "labels": [2], "scores": [.9]},
    {"boxes": [[0, 0, 1, 1]], "labels": [1], "scores": [float("nan")]},
    {"boxes": [[0, 0, 1, 1]], "labels": [], "scores": [.9]},
])
def test_malformed_or_background_outputs_cannot_become_disease_evidence(output):
    with pytest.raises(ValueError):
        detection_result(output, detector_metadata(), 200, 100)


@pytest.mark.parametrize("architecture", ["fasterrcnn_mobilenet_v3_large_320_fpn", "fasterrcnn_resnet50_fpn_v2"])
def test_real_cpu_checkpoint_reloads_the_coco_frozen_norm_structure(tmp_path, monkeypatch, architecture):
    import torch
    from torch import nn
    from torchvision.ops.misc import FrozenBatchNorm2d
    torch.set_num_threads(2)
    metadata = detector_metadata()
    metadata['architecture'] = architecture
    model = build_detector(metadata)
    assert any(isinstance(layer, FrozenBatchNorm2d) for layer in model.modules())
    assert not any(isinstance(layer, nn.BatchNorm2d) for layer in model.modules())
    assert model.roi_heads.box_predictor.cls_score.out_features == 2  # background + 1 foreground
    torch.save(model.state_dict(), tmp_path / "weights.pt")
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    del model
    predictor = DetectorPredictor(tmp_path, "cpu")
    received = []
    class EmptyDetector:
        def __call__(self, images):
            received.append(images[0].shape)
            return [{"boxes": torch.empty((0, 4)), "labels": torch.empty(0, dtype=torch.int64),
                     "scores": torch.empty(0)}]
    predictor.model = EmptyDetector()
    photo = BytesIO(); Image.new("RGB", (200, 100), "green").save(photo, format="JPEG")
    photo.seek(12)  # BytesIO caller position must not corrupt decoding.
    result = predictor.predict(photo)
    assert received == [torch.Size([3, 100, 200])]
    assert result["candidates"] == [] and result["image_width"] == 200


@pytest.mark.parametrize("has_box", [False, True])
def test_registry_accepts_reviewed_single_foreground_scope_but_no_box_is_not_healthy(tmp_path, monkeypatch, has_box):
    from services.api.app import models
    metadata = detector_metadata(); directory = tmp_path / "carrot"; directory.mkdir()
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (directory / "weights.pt").write_bytes(b"no-network-test")
    output = {"boxes": [[20, 10, 80, 50]] if has_box else [],
              "labels": [1] if has_box else [], "scores": [.95] if has_box else []}
    class FakePredictor:
        def __init__(self, *args): pass
        def predict(self, image): return detection_result(output, metadata, 200, 100)
    monkeypatch.setattr(models, "DetectorPredictor", FakePredictor)
    settings = SimpleNamespace(root=Path(__file__).resolve().parents[2], models=tmp_path,
                               device="cpu", allow_experimental_models=True)
    registry = models.ModelRegistry(settings, SimpleNamespace(get=lambda _: None))
    assert registry.metadata("carrot")["labels"] == metadata["labels"]
    result = registry.predict("carrot", tmp_path / "unused.jpg")
    assert result["status"] == ("identified" if has_box else "uncertain")
    assert bool(result["disease_id"]) is has_box
    assert all(item["id"] != "healthy" for item in result["candidates"])
    metadata["development_only"] = True
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    assert registry.metadata("carrot") is None


def test_image_evidence_preserves_each_detected_box_and_its_image_identity():
    from services.api.app.evidence import aggregate_images
    prediction = {**detection_result({"boxes": [[20, 10, 80, 50]], "labels": [1], "scores": [.95]}, detector_metadata(), 200, 100),
                  "image_id": "second", "status": "identified", "disease_id": "carrot_alternaria_leaf_blight",
                  "title": "疑似胡萝卜链格孢叶枯病", "model_version": "unit"}
    result = aggregate_images({"crop": "carrot", "images": [{"id": "first"}, {"id": "second"}],
                               "versions": [prediction]})
    first, second = result["evidence"]["image_results"]
    assert "detections" not in first
    assert second["image_id"] == "second" and second["detections"][0]["box"] == [.1, .1, .4, .5]
    assert result["evidence"]["healthy_reference_images"] == 0


def acceptance_report():
    return {"task": "disease_detection", "split": "test", "labels": ["carrot_alternaria_leaf_blight"],
            "metrics": {"AP50": .7, "AP50_95": .4, "images": 30, "foreground_classes": 1,
                        "model_output_cap": 50, "coco_max_dets": [1, 10, 100]},
            "operating_point": {"threshold": .8, "iou_threshold": .5, "tp": 80, "fp": 20,
                                "fn": 20, "precision": .8, "recall": .8,
                                "images": 30, "annotated_boxes": 100}}


@pytest.mark.parametrize("problem", ["classifier", "val", "nan", "low_ap", "fake_precision", "iou", "support", "classes"])
def test_detection_gate_cannot_be_replaced_by_classification_or_inconsistent_metrics(problem):
    report = acceptance_report()
    require_detection_metrics(report)
    if problem == "classifier": report = {"accuracy": .99, "macro_f1": .99, "counts": [50, 50]}
    elif problem == "val": report["split"] = "val"
    elif problem == "nan": report["metrics"]["AP50"] = float("nan")
    elif problem == "low_ap": report["metrics"]["AP50"] = .49
    elif problem == "fake_precision": report["operating_point"]["precision"] = 1.
    elif problem == "iou": report["operating_point"]["iou_threshold"] = .1
    elif problem == "support": report["operating_point"]["annotated_boxes"] = 101
    elif problem == "classes": report["metrics"]["foreground_classes"] = 2
    with pytest.raises(ValueError): require_detection_metrics(report)


def test_detection_export_binds_the_actual_model_manifest_threshold_and_report(tmp_path):
    import hashlib
    source = tmp_path/"source"; source.mkdir()
    metadata = {**detector_metadata(), "manifest_sha256": "frozen-manifest", "development_only": True,
                "development_ready": False, "threshold_selection_eligible": True, "recipe_sha256": "locked-recipe"}
    (source/"metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (source/"weights.pt").write_bytes(b"identity-only-export-unit")
    report = {**acceptance_report(), "manifest_sha256": "frozen-manifest", "recipe_sha256": "locked-recipe",
              "metadata_sha256": hashlib.sha256((source/"metadata.json").read_bytes()).hexdigest(),
              "weights_sha256": hashlib.sha256((source/"weights.pt").read_bytes()).hexdigest()}
    path = tmp_path/"report.json"; path.write_text(json.dumps(report), encoding="utf-8")
    grid = [{"threshold": round(t/100,2), "tp": 80 if t==80 else 5, "fp": 20,
             "fn": 20 if t==80 else 95, "precision": .8 if t==80 else .2,
             "recall": .8 if t==80 else .05} for t in range(5,100)]
    validation = {"eligible": True, **grid[75], "grid": grid}
    (source/"validation-operating-point.json").write_text(json.dumps(validation),encoding="utf-8")
    complete = {"operating_point_sha256": hashlib.sha256((source/"validation-operating-point.json").read_bytes()).hexdigest(),
                "metadata_sha256":report["metadata_sha256"],"weights_sha256":report["weights_sha256"],
                "recipe_sha256":"locked-recipe"}
    (source/"training-complete.json").write_text(json.dumps(complete),encoding="utf-8")
    original = (source/"metadata.json").read_bytes()
    output = tmp_path/"preview"
    exported = export_detection_preview(source, output, report, path)
    assert (source/"metadata.json").read_bytes() == original
    assert exported["development_only"] is exported["validated"] is exported["field_verified"] is False
    assert exported["development_ready"] and exported["test_report"]["task"] == "disease_detection"
    path.write_text(json.dumps({**report, "split": "val"}), encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        export_detection_preview(source, tmp_path/"bad-preview", report, path)
    assert not (tmp_path/"bad-preview").exists()
    metadata["threshold_selection_eligible"] = False
    (source/"metadata.json").write_text(json.dumps(metadata),encoding="utf-8")
    with pytest.raises(ValueError, match="no eligible"):
        export_detection_preview(source, tmp_path/"invalid-val-preview", report, path)
    assert not (tmp_path/"invalid-val-preview").exists()
