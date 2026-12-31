import importlib.util
from pathlib import Path
import sys

from ml.agrivision_ml import architecture_available
from ml.agrivision_ml.model_bundle import read_bundle, read_bundle_metadata
from ml.agrivision_ml.detection import DETECTION_TASK, DetectorPredictor, valid_detection_metadata

from .crops import CROP_NAMES
from .owner_trial import deployment_eligible, is_owner_trial
from .admin_field_trial import admin_trial_active


class ModelRegistry:
    def __init__(self, settings, knowledge):
        self.settings = settings
        self.knowledge = knowledge
        self.cache = {}

    def metadata(self, crop):
        return self._metadata(crop)[0]

    def _metadata(self, crop, *, for_prediction=False):
        path = self.settings.models / crop / "metadata.json"
        try:
            previous = self.cache.get(crop)
            read = read_bundle(path.parent, previous_identity=previous[0] if previous else None,
                               for_prediction=for_prediction,
                               **({'verify_legacy': True} if getattr(self.settings, 'inference_verify_packages', False) or admin_trial_active(self.settings) else {}))
            raw = read.metadata
            if getattr(self.settings, 'inference_verify_packages', False):
                from .inference_package_guard import verify_node_read
                verify_node_read(read)
            labels = raw["labels"]
            detection = raw.get("task") == DETECTION_TASK
            valid = (
                deployment_eligible(self.settings, path.parent, raw, crop) and raw.get("crop") == crop
                and (valid_detection_metadata(raw) if detection else architecture_available(raw.get("architecture")))
                and len(labels) >= (1 if detection else 2) and len(set(labels)) == len(labels)
                and isinstance(raw.get("version"), str) and bool(raw["version"])
                and isinstance(raw.get("input_size"), int) and 64 <= raw["input_size"] <= 1024
                and isinstance(raw.get("label_names"), dict) and set(labels) <= set(raw["label_names"])
                # 模型标签属于模型包，资料卡可随后补充；仍校验作物命名空间，避免跨作物装载。
                and all(
                    label == "healthy" or label.startswith(crop + "_")
                    or (self.knowledge.get(label) or {}).get("crop") == crop
                    for label in labels
                )
                and (path.parent / "weights.pt").is_file()
                and 0 < raw.get("threshold", 0) < 1
                and (detection or 0 <= raw.get("margin", -1) < 1)
            )
            return (raw, read) if valid else (None, None)
        except (OSError, ValueError, KeyError, TypeError):
            return None, None

    def unavailable_reason(self, crop):
        """Why `metadata` rejected an expert; never builds a predictor; v2 verifies its bound weight hash."""
        path = self.settings.models / crop / "metadata.json"
        try:
            raw = read_bundle_metadata(path.parent)
        except FileNotFoundError:
            return "expert_not_found"
        except (OSError, ValueError):
            return "expert_unreadable"
        if not isinstance(raw, dict):
            return "expert_unreadable"
        if is_owner_trial(raw):
            return "expert_not_permitted"
        return "expert_disabled"

    def status(self):
        torch_available = importlib.util.find_spec("torch") is not None
        statuses = []
        for crop, name in CROP_NAMES.items():
            metadata = self.metadata(crop) or {}
            ready = bool(metadata) and torch_available
            status = {
                "crop": crop,
                "name": name,
                "ready": ready,
                "classes": len(metadata.get("labels", [])),
                # 范围来自当前通过校验的模型包，不能把计划中的类别当成已开放能力。
                "labels": metadata.get("labels", []) if ready else [],
                "label_names": metadata.get("label_names", {}) if ready else {},
                "version": metadata.get("version"),
                "experimental": bool(metadata.get("development_ready")) and not metadata.get("validated"),
            }
            if is_owner_trial(metadata):
                status.update(release_stage="owner_local_trial", quality_gate_passed=False,
                              validation_scope="owner-local-functional-trial")
            if admin_trial_active(self.settings):
                status.update(experimental=True, field_verified=False,
                              validation_scope="authenticated-admin-field-trial")
            statuses.append(status)
        return statuses

    def predict(self, crop, image_path: Path):
        metadata, read = self._metadata(crop, for_prediction=True)
        if metadata is None or importlib.util.find_spec("torch") is None:
            return {"status": "needs_model", "title": "图片已保存，识别模型准备中", "candidates": [], "disease_id": None, "model_version": None}
        try:
            if str(self.settings.root) not in sys.path:
                sys.path.insert(0, str(self.settings.root))
            from ml.agrivision_ml.inference import Predictor, rejection_indices
            weights = self.settings.models / crop / "weights.pt"
            metadata_file = weights.parent / "metadata.json"
            if not metadata_file.is_file():
                metadata_file = weights.parent / "bundle.json"
            stamp = read.identity if read.identity is not None else (weights.stat().st_mtime_ns, metadata_file.stat().st_mtime_ns)
            cached = self.cache.get(crop)
            if cached is None or cached[0] != stamp:
                predictor = DetectorPredictor if metadata.get("task") == DETECTION_TASK else Predictor
                kwargs = {"_bundle_read": read} if read.identity is not None else {}
                cached = (stamp, predictor(weights.parent, self.settings.device, **kwargs))
                self.cache[crop] = cached
            if is_owner_trial(metadata) and getattr(cached[1], "metadata", None) != metadata:
                raise ValueError("Owner trial metadata changed during predictor loading")
            if metadata.get("task") == DETECTION_TASK:
                result = cached[1].predict(image_path)
                candidates = result["candidates"]
                top = candidates[0] if candidates else None
                return {**result, "status": "identified" if top else "uncertain",
                    "title": "疑似" + top["name"] if top else "未检出本版支持的病斑，请补充清晰近照",
                    "disease_id": top["id"] if top else None, "model_version": metadata["version"],
                    "experimental": metadata.get("validated") is not True,
                    "validation_scope": "field-verified" if metadata.get("field_verified") is True else "public-dataset-detection-internal-test"}
            ood = None
            if metadata.get("ood") is not None:
                result = cached[1].predict_with_ood(image_path)
                candidates, ood = result["candidates"], result["ood"]
            else:
                candidates = cached[1].predict(image_path)
            top = candidates[0]
            confidence_passed = top["score"] >= metadata["threshold"] and top["score"] - candidates[1]["score"] >= metadata["margin"]
            policy = metadata.get("decision_policy", "ood_and_confidence") if ood is not None else "legacy_confidence"
            if policy not in {"legacy_confidence", "ood_and_confidence", "ood_only"}:
                raise ValueError("Unsupported model decision policy")
            accepted = True if policy == "ood_only" else confidence_passed
            rejection = None
            rejected_labels = {metadata["labels"][index] for index in rejection_indices(metadata)}
            if top["id"] in rejected_labels:
                accepted, rejection = False, "rejection_label"
            if ood is not None:
                if ood.get("status") != "calibrated" or ood.get("rejected") is None:
                    accepted, rejection = False, "ood_uncalibrated"
                elif ood["rejected"]:
                    accepted, rejection = False, "ood"
            if not accepted and rejection is None:
                rejection = "low_confidence"
            disease_id = top["id"] if accepted and top["id"] != "healthy" else None
            title = "未发现已支持病害的明显特征" if accepted and top["id"] == "healthy" else ("疑似" + top["name"] if accepted else "需要补充信息后再判断")
            if rejection in {"ood", "rejection_label"}:
                title = "可能属于本版未覆盖的症状，请补充资料复核"
            elif rejection == "ood_uncalibrated":
                title = "本版未知症状校验尚未就绪，暂不判断具体病害"
            experimental = bool(metadata.get('development_ready')) and not metadata.get('validated',False)
            result = {"status": "identified" if accepted else "uncertain", "title": title, "candidates": candidates, "disease_id": disease_id, "model_version": metadata["version"],'experimental':experimental,'validation_scope':'field-verified' if metadata.get('field_verified') is True else 'public-dataset-internal-test'}
            if is_owner_trial(metadata):
                result.update(validation_scope="owner-local-functional-trial", quality_gate_passed=False)
            if admin_trial_active(self.settings):
                result.update(experimental=True, field_verified=False, reference_only=not accepted,
                              validation_scope="authenticated-admin-field-trial")
            if rejection:
                result["rejection_reason"] = rejection
            if ood is not None:
                result["ood"] = ood
                result.update(decision_policy=policy, confidence_passed=confidence_passed)
            return result
        except (ImportError, RuntimeError, OSError, ValueError, KeyError):
            # The UI receives a stable state rather than a traceback or invented label.
            return {"status": "model_error", "title": "识别服务暂时不可用，图片已保存", "candidates": [], "disease_id": None, "model_version": metadata.get("version")}
