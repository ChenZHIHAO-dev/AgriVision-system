"""Native lesion detection, kept separate from whole-image classification probabilities."""
from io import BytesIO
from pathlib import Path
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone

from .model_bundle import prediction_read

DETECTION_TASK = "disease_detection"
DETECTION_ARCHITECTURE = "fasterrcnn_mobilenet_v3_large_320_fpn"
DETECTION_ARCHITECTURES = (DETECTION_ARCHITECTURE, "fasterrcnn_resnet50_fpn_v2")
DETECTION_GATE = {"AP50": .50, "AP50_95": .25, "precision": .80, "recall": .50}


def require_detection_metrics(report):
    """Detection has foreground boxes and AP/P/R; it has no fabricated healthy class."""
    if (report.get("task") != DETECTION_TASK or report.get("split") != "test"
            or not isinstance(report.get("labels"), list) or len(report["labels"]) != 1):
        raise ValueError("Detection acceptance requires a single-foreground held-out test report")
    metrics, point = report["metrics"], report["operating_point"]
    if (metrics.get("foreground_classes") != len(report["labels"])
            or metrics.get("coco_max_dets") != [1, 10, 100]
            or point.get("iou_threshold") != .5):
        raise ValueError("Detection evaluation class/IoU/AP protocol differs")
    for key in ("AP50", "AP50_95"):
        value = metrics[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid detection AP")
    for key in ("tp", "fp", "fn", "images", "annotated_boxes"):
        if type(point[key]) is not int or point[key] < 0:
            raise ValueError("Invalid detection support/counts")
    if (type(metrics["images"]) is not int or metrics["images"] != point["images"]
            or point["images"] < 20 or point["annotated_boxes"] < 20
            or point["tp"] + point["fn"] != point["annotated_boxes"]):
        raise ValueError("Detection acceptance requires >=20 test frames/boxes and consistent counts")
    precision = point["tp"] / max(1, point["tp"] + point["fp"])
    recall = point["tp"] / max(1, point["tp"] + point["fn"])
    if any(not isinstance(point[key], (int, float)) or not math.isfinite(point[key])
           or not math.isclose(point[key], value, rel_tol=0., abs_tol=1e-8)
           for key, value in (("precision", precision), ("recall", recall))):
        raise ValueError("Detection precision/recall disagree with TP/FP/FN")
    if not (metrics["AP50"] >= DETECTION_GATE["AP50"]
            and metrics["AP50_95"] >= DETECTION_GATE["AP50_95"]
            and precision >= DETECTION_GATE["precision"] and recall >= DETECTION_GATE["recall"]):
        raise ValueError("Detection gate requires AP50>=.50, AP50:95>=.25, precision>=.80 and recall>=.50")


def export_detection_preview(source, output, report, report_path):
    """Export a new audited copy. Preserve the development source and its identity."""
    source, output, report_path = Path(source), Path(output), Path(report_path)
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    if not valid_detection_metadata(metadata) or metadata["labels"] != report.get("labels"):
        raise ValueError("Detection report and source labels/task differ")
    require_detection_metrics(report)
    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    if metadata.get("threshold_selection_eligible") is not True:
        raise ValueError("Validation supplied no eligible detection threshold")
    complete = json.loads((source/"training-complete.json").read_text(encoding="utf-8"))
    validation_path = source/"validation-operating-point.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if (complete["operating_point_sha256"] != digest(validation_path)
            or complete["weights_sha256"] != report["weights_sha256"]
            or complete["metadata_sha256"] != report["metadata_sha256"]
            or complete["recipe_sha256"] != metadata["recipe_sha256"]
            or report["recipe_sha256"] != metadata["recipe_sha256"]
            or validation.get("eligible") is not True):
        raise ValueError("Locked validation operating-point identity changed")
    grid = validation["grid"]
    if [point["threshold"] for point in grid] != [round(value/100,2) for value in range(5,100)]:
        raise ValueError("Validation detection threshold grid changed")
    eligible = []
    for point in grid:
        counts = [point[key] for key in ("tp", "fp", "fn")]
        if (any(type(value) is not int or value < 0 for value in counts)
                or not math.isclose(point["precision"], counts[0]/max(1,counts[0]+counts[1]),abs_tol=1e-9)
                or not math.isclose(point["recall"], counts[0]/max(1,counts[0]+counts[2]),abs_tol=1e-9)):
            raise ValueError("Validation detection operating statistics disagree")
        if point["precision"] >= .80 and point["tp"] >= 20:
            eligible.append(point)
    if not eligible:
        raise ValueError("Validation supplied no eligible detection threshold")
    selected = max(eligible,key=lambda point:(point["recall"],point["precision"],point["threshold"]))
    if any(validation[key] != selected[key] for key in ("threshold","tp","fp","fn","precision","recall")):
        raise ValueError("Validation operating point differs from the fixed selection rule")
    if validation["threshold"] != metadata["threshold"]:
        raise ValueError("Validation and runtime detection thresholds differ")
    if (digest(source/"weights.pt") != report["weights_sha256"]
            or digest(source/"metadata.json") != report["metadata_sha256"]
            or metadata["manifest_sha256"] != report["manifest_sha256"]
            or metadata["threshold"] != report["operating_point"]["threshold"]
            or metadata["detector"]["max_detections"] != report["metrics"]["model_output_cap"]
            or json.loads(report_path.read_text(encoding="utf-8")) != report):
        raise ValueError("Detection source, operating point or on-disk report identity changed")
    record = {"stage": "admin_internal_preview", "validation_task": DETECTION_TASK,
              "source_weights_sha256": report["weights_sha256"],
              "source_metadata_sha256": report["metadata_sha256"],
              "manifest_sha256": report["manifest_sha256"],
              "evaluation_report_sha256": digest(report_path), "acceptance_rule": DETECTION_GATE,
              "validation_operating_point_sha256": digest(validation_path),
              "training_complete_sha256": digest(source/"training-complete.json"),
              "internal_acceptance_passed": True, "field_verified": False,
              "limitations": report.get("limitations", [])}
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source/"weights.pt", output/"weights.pt")
    shutil.copy2(report_path, output/"evaluation-holdout.json")
    metadata.update(version=metadata["version"]+"-internal-preview-"+datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"),
                    validated=False, field_verified=False, development_only=False, development_ready=True,
                    release_stage="admin_internal_preview", internal_acceptance_passed=True,
                    source_development_only=metadata.get("development_only", False),
                    weights_sha256=report["weights_sha256"], preview_release=record, test_report=report)
    (output/"release-record.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (output/"metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return metadata


def valid_detection_metadata(metadata):
    """Lightweight capability check; no torch import, downloads or model loading."""
    try:
        labels = metadata["labels"]
        config = metadata["detector"]
        crop = metadata["crop"]
        return bool(
            metadata.get("task") == DETECTION_TASK
            and metadata.get("architecture") in DETECTION_ARCHITECTURES
            and isinstance(crop, str) and crop
            and isinstance(labels, list) and 1 <= len(labels) == len(set(labels))
            and all(isinstance(label, str) and label.startswith(crop + "_")
                    and label != crop + "_other" for label in labels)
            and isinstance(metadata.get("label_names"), dict)
            and all(isinstance(metadata["label_names"].get(label), str)
                    and metadata["label_names"][label].strip() for label in labels)
            and type(config["min_size"]) is int and type(config["max_size"]) is int
            and 64 <= config["min_size"] <= config["max_size"] <= 2048
            and config["min_size"] == metadata.get("input_size")
            and type(config["max_detections"]) is int and 1 <= config["max_detections"] <= 100
            and isinstance(config["nms_iou_threshold"], (float, int))
            and math.isfinite(config["nms_iou_threshold"])
            and 0 < config["nms_iou_threshold"] < 1
            and config["box_format"] == "normalized_xyxy"
            and config["normalization"] == "frozen_batch_norm"
            and isinstance(metadata["threshold"], (float, int))
            and math.isfinite(metadata["threshold"]) and 0 < metadata["threshold"] < 1
        )
    except (KeyError, TypeError, ValueError):
        return False


def build_detector(metadata):
    if not valid_detection_metadata(metadata):
        raise ValueError("Invalid lesion detector metadata")
    from torchvision.models.detection import (
        fasterrcnn_mobilenet_v3_large_320_fpn, fasterrcnn_resnet50_fpn_v2,
    )

    config = metadata["detector"]
    # Runtime never fetches pretrained weights. The bundle contains all parameters.
    factory = {DETECTION_ARCHITECTURE: fasterrcnn_mobilenet_v3_large_320_fpn,
               "fasterrcnn_resnet50_fpn_v2": fasterrcnn_resnet50_fpn_v2}[metadata["architecture"]]
    model = factory(
        weights=None, weights_backbone=None, num_classes=len(metadata["labels"]) + 1,
        min_size=config["min_size"], max_size=config["max_size"],
        box_score_thresh=metadata["threshold"], box_nms_thresh=config["nms_iou_threshold"],
        box_detections_per_img=config["max_detections"],
    )
    # COCO initialization uses FrozenBatchNorm; weights=None otherwise builds
    # ordinary BatchNorm. Recreate the exact trained modules without downloads.
    from torch import nn
    from torchvision.ops.misc import FrozenBatchNorm2d
    def frozen_norm(module):
        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm2d):
                setattr(module, name, FrozenBatchNorm2d(child.num_features, eps=child.eps))
            else:
                frozen_norm(child)
    frozen_norm(model)
    return model


def detection_result(output, metadata, width, height):
    """Keep actual foreground detections; an empty result does not imply healthy."""
    if width <= 0 or height <= 0:
        raise ValueError("Invalid detection image dimensions")
    fields = [output[name] for name in ("boxes", "labels", "scores")]
    fields = [value.detach().cpu().tolist() if hasattr(value, "detach") else list(value) for value in fields]
    boxes, indices, scores = fields
    if not len(boxes) == len(indices) == len(scores):
        raise ValueError("Detector output columns differ")
    labels = metadata["labels"]
    detections = []
    for box, index, score in zip(boxes, indices, scores):
        if (type(index) is not int or not 1 <= index <= len(labels)
                or len(box) != 4 or not all(math.isfinite(float(value)) for value in [*box, score])
                or not 0 <= score <= 1):
            raise ValueError("Invalid foreground detection")
        if score < metadata["threshold"]:
            continue
        x1, y1, x2, y2 = [max(0., min(float(value), limit))
                          for value, limit in zip(box, (width, height, width, height))]
        if x2 <= x1 or y2 <= y1:
            continue
        label = labels[index - 1]
        detections.append({"id": label, "name": metadata["label_names"][label],
            "score": round(float(score), 6),
            "box": [round(x1/width, 7), round(y1/height, 7), round(x2/width, 7), round(y2/height, 7)]})
    detections.sort(key=lambda value: value["score"], reverse=True)
    detections = detections[:metadata["detector"]["max_detections"]]
    candidates = {}
    for item in detections:
        candidates.setdefault(item["id"], {key: item[key] for key in ("id", "name", "score")})
    return {"prediction_type": "lesion_detection", "box_format": "normalized_xyxy",
            "image_width": width, "image_height": height, "detections": detections,
            "candidates": list(candidates.values())[:3]}


class DetectorPredictor:
    def __init__(self, bundle, device="auto", *, _bundle_read=None):
        import torch
        from .inference import select_device
        read = prediction_read(bundle, _bundle_read)
        self.metadata = read.metadata
        if not valid_detection_metadata(self.metadata):
            raise ValueError("Invalid lesion detector metadata")
        self.device = select_device(device)
        self.labels = self.metadata["labels"]
        weights = bundle / "weights.pt"
        if self.metadata.get("weights_sha256"):
            if read.identity is not None:
                actual = read.identity[2]
            else:
                with weights.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != self.metadata["weights_sha256"]:
                raise ValueError("Lesion detector weights identity changed")
        self.model = build_detector(self.metadata)
        self.model.load_state_dict(torch.load(BytesIO(read.weights_content) if read.identity is not None else weights,
                                              map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()

    def predict(self, path):
        import torch
        from torchvision.transforms.functional import to_tensor
        from .preprocessing.images import decode_rgb
        content = path.getvalue() if isinstance(path, BytesIO) else Path(path).read_bytes()
        with decode_rgb(content) as image:
            width, height = image.size
            tensor = to_tensor(image).to(self.device)
        with torch.inference_mode():
            output = self.model([tensor])[0]
        return detection_result(output, self.metadata, width, height)
