"""Identify the crop independently of disease classifiers and case records."""

import importlib.util
import math
import sys
from io import BytesIO
from threading import Lock

from ml.agrivision_ml import architecture_available
from ml.agrivision_ml.model_bundle import read_bundle

from .schemas import CropCandidate, CropOODEvidence, CropRecognitionResponse
from .owner_trial import deployment_eligible, is_owner_trial
from .admin_field_trial import admin_trial_active


BUNDLE_NAME = "crop-identification"
UNRECOGNIZED_LABELS = {"other", "unknown"}


class CropRecognizer:
    def __init__(self, settings):
        self.settings = settings
        self.bundle = settings.models / BUNDLE_NAME
        self.weights = self.bundle / "weights.pt"
        self.metadata_path = self.bundle / "metadata.json"
        self._cache = None
        self._lock = Lock()

    def metadata(self):
        return self._metadata()[0]

    def _metadata(self, *, for_prediction=False):
        try:
            read = read_bundle(self.bundle, previous_identity=self._cache[0] if self._cache else None,
                               for_prediction=for_prediction,
                               **({'verify_legacy': True} if getattr(self.settings, 'inference_verify_packages', False) or admin_trial_active(self.settings) else {}))
            raw = read.metadata
            if getattr(self.settings, 'inference_verify_packages', False):
                from .inference_package_guard import verify_node_read
                verify_node_read(read)
            labels = raw["labels"]
            names = raw["label_names"]
            temperature = raw.get("temperature", 1.0)
            valid = (
                raw.get("task") == "crop_identification"
                # 与病害模型共用发布开关：内部评估包可用于本地联调，未审核包不会自动开放。
                and deployment_eligible(self.settings, self.bundle, raw, BUNDLE_NAME)
                and architecture_available(raw.get("architecture"))
                and isinstance(labels, list)
                and 2 <= len(labels) == len(set(labels))
                and all(isinstance(label, str) and label and label == label.strip() for label in labels)
                and bool(set(labels) - UNRECOGNIZED_LABELS)
                and isinstance(names, dict)
                and all(isinstance(names.get(label), str) and names[label].strip() for label in labels)
                and isinstance(raw.get("version"), str)
                and bool(raw["version"].strip())
                and type(raw.get("input_size")) is int
                and 64 <= raw["input_size"] <= 1024
                and 0 < raw.get("threshold", 0) < 1
                and 0 <= raw.get("margin", -1) < 1
                and math.isfinite(temperature)
                and temperature > 0
                and self.weights.is_file()
                and importlib.util.find_spec("torch") is not None
                and importlib.util.find_spec("torchvision") is not None
            )
            return (raw, read) if valid else (None, None)
        except (OSError, ValueError, KeyError, TypeError):
            return None, None

    def status(self):
        metadata = self.metadata()
        status = {
            "ready": metadata is not None,
            "labels": metadata["labels"] if metadata else [],
            "label_names": metadata["label_names"] if metadata else {},
            "version": metadata["version"] if metadata else None,
            "experimental": bool(metadata and metadata.get("validated") is not True),
        }
        if metadata is not None and is_owner_trial(metadata):
            status.update(release_stage="owner_local_trial", quality_gate_passed=False,
                          validation_scope="owner-local-functional-trial")
        return status

    def selective_leaf_labels(self):
        if not getattr(self.settings, "allow_experimental_leaf_gate", False) or self._cache is None:
            return None
        if is_owner_trial(getattr(self._cache[1], "metadata", {})) and self.metadata() is None:
            return None
        runtime = getattr(self._cache[1], "_leaf_gate_runtime", None)
        return runtime.eligible_crop_labels if runtime is not None else None

    def predict(self, image: BytesIO) -> CropRecognitionResponse:
        metadata, read = self._metadata(for_prediction=True)
        if metadata is None:
            return CropRecognitionResponse(status="model_unavailable")
        try:
            if str(self.settings.root) not in sys.path:
                sys.path.insert(0, str(self.settings.root))
            from ml.agrivision_ml.inference import Predictor

            metadata_file = self.metadata_path if self.metadata_path.is_file() else self.bundle / "bundle.json"
            stamp = read.identity if read.identity is not None else (self.weights.stat().st_mtime_ns, metadata_file.stat().st_mtime_ns)
            with self._lock:
                if self._cache is None or self._cache[0] != stamp:
                    kwargs = {"_bundle_read": read} if read.identity is not None else {}
                    if getattr(self.settings, "allow_experimental_leaf_gate", False):
                        if not self.settings.allow_experimental_models:
                            raise ValueError("Selective leaf routing requires explicit experimental-model opt-in")
                        candidate = Predictor(self.bundle, self.settings.device, allow_experimental_leaf_gate=True, **kwargs)
                    else:
                        candidate = Predictor(self.bundle, self.settings.device, **kwargs)
                    self._cache = stamp, candidate
                predictor = self._cache[1]
            if predictor.metadata != metadata:
                raise ValueError("Crop model metadata changed during load")
            context_predict = getattr(predictor, "predict_context", None)
            ood = None
            if metadata.get("ood") is not None and not isinstance(metadata["ood"], dict):
                raise ValueError("Invalid crop OOD configuration")
            if callable(context_predict):
                context = context_predict(image)
                raw_candidates = context["candidates"]
                organ = {key: context[key] for key in (
                    "organ", "organ_source", "organ_status", "organ_score", "organ_candidates",
                )}
                if metadata.get("ood") is not None:
                    if not isinstance(context.get("ood"), dict):
                        raise ValueError("Configured crop OOD evidence is missing")
                    ood = CropOODEvidence.model_validate(context["ood"])
                    if (ood.method != metadata["ood"].get("method")
                            or ood.score_direction != "higher_is_unknown"):
                        raise ValueError("Crop OOD method differs from the loaded bundle")
                    if ood.status == "calibrated":
                        if (ood.score is None or ood.threshold is None or ood.rejected is None
                                or ood.threshold != metadata["ood"].get("threshold")
                                or ood.rejected != (ood.score > ood.threshold)):
                            raise ValueError("Crop OOD decision differs from its score or calibration")
                elif context.get("ood") is not None:
                    raise ValueError("Unconfigured crop OOD evidence")
            else:
                # Older adapters/stubs have no visual organ evidence. Schema
                # defaults explicitly report unavailable rather than guess.
                raw_candidates, organ = predictor.predict(image), {}
                if metadata.get("ood") is not None:
                    raise ValueError("Crop adapter cannot provide configured OOD evidence")
            candidates = [
                CropCandidate(
                    id=item["id"], name=metadata["label_names"][item["id"]], score=item["score"]
                )
                for item in raw_candidates
            ]
            top, second = candidates[:2]
            accepted = (
                top.id not in UNRECOGNIZED_LABELS
                and top.score >= metadata["threshold"]
                and top.score - second.score >= metadata["margin"]
            )
            rejection = None
            if ood is not None:
                if ood.status != "calibrated" or ood.rejected is None:
                    accepted, rejection = False, "ood_uncalibrated"
                elif ood.rejected:
                    accepted, rejection = False, "ood"
            return CropRecognitionResponse(
                status="recognized" if accepted else "uncertain",
                crop_id=top.id if accepted else None,
                candidates=candidates,
                model_version=metadata["version"],
                experimental=metadata.get("validated") is not True,
                ood=ood,
                rejection_reason=rejection,
                **organ,
            )
        except (ImportError, RuntimeError, OSError, ValueError, KeyError, TypeError):
            return CropRecognitionResponse(
                status="service_error", model_version=metadata["version"],
                experimental=metadata.get("validated") is not True,
            )
