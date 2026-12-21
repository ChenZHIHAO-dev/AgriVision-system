"""Decide photo routing from model evidence; no crop or organ guessed from the UI."""

from .crops import CROP_NAMES

ORGAN_NAMES = {"leaf": "叶片", "edible_organ": "果实或根", "whole_plant": "整株"}


def routing_decision(recognition, registry, *, override=None, label_names=None, expected_crop=None,
                     selective_leaf_labels=None):
    data = recognition if isinstance(recognition, dict) else recognition.model_dump()
    candidates = [item for item in data.get("candidates", []) if item["id"] not in {"other", "unknown"}]
    crop_id = override or (data.get("crop_id") if data.get("status") == "recognized" else None)
    names = {**CROP_NAMES, **(label_names or {}), **{item["id"]: item["name"] for item in candidates}}
    organ = data.get("organ", "unknown")
    organ_status = data.get("organ_status", "unavailable")
    if selective_leaf_labels is not None and crop_id not in selective_leaf_labels:
        organ, organ_status = "unknown", "unvalidated"
    # A legacy crop model has no organ head. Its crop confidence cannot supply
    # missing organ evidence, including after a manual crop correction.
    if organ_status != "recognized" or data.get("organ_source") != "model":
        organ = "unknown"
    routing = {
        "crop_id": crop_id,
        "crop_name": names.get(crop_id, "作物待确认"),
        "crop_source": "user_confirmed" if override else "model",
        "crop_candidates": candidates[:2],
        "crop_model_version": data.get("model_version"),
        "organ": organ,
        "organ_name": ORGAN_NAMES.get(organ, "部位待判断"),
        "organ_source": data.get("organ_source", "unavailable"),
        "organ_status": organ_status,
        "organ_score": data.get("organ_score"),
    }
    if data.get("ood") is not None:
        routing["crop_ood"] = data["ood"]
    result = {"routing": routing, "organ": organ, "status": "uncertain", "title": "照片已收到，暂未形成可靠判断",
              "candidates": [], "disease_id": None, "model_version": None,
              "experimental": bool(data.get("experimental"))}

    def outcome(status, title, reason):
        routing["decision"] = reason
        result.update(status=status, title=title, rejection_reason=reason)
        return result

    if not override and data.get("status") == "service_error":
        return outcome("model_error", "作物识别暂时不可用，照片已保存", "crop_service_error")
    if not override and data.get("status") == "model_unavailable":
        return outcome("needs_model", "作物识别模型尚未就绪，照片已保存", "crop_model_unavailable")
    if data.get("ood") is not None:
        evidence = data["ood"]
        if (not isinstance(evidence, dict) or evidence.get("status") != "calibrated"
                or type(evidence.get("rejected")) is not bool):
            return outcome("uncertain", "本版作物未知校验尚未就绪，照片已保存", "crop_ood_uncalibrated")
        if evidence["rejected"] or data.get("rejection_reason") == "ood":
            return outcome("uncertain", "照片可能超出本版作物识别范围，可补图或描述症状", "crop_ood")
    if not crop_id:
        return outcome("needs_crop_confirmation", "暂不能确认作物，请核对照片后的候选", "crop_uncertain")
    if expected_crop and crop_id != expected_crop:
        return outcome("needs_crop_confirmation", "这张照片可能属于另一种作物，请分别建立记录", "crop_mismatch")
    if crop_id not in CROP_NAMES or registry.metadata(crop_id) is None:
        return outcome("unsupported_crop_disease", routing["crop_name"] + "病害模型尚未就绪，可继续描述症状", "disease_model_unavailable")
    if organ != "leaf":
        if organ in {"edible_organ", "whole_plant"}:
            title = "识别到" + ORGAN_NAMES[organ] + "，请补拍清晰的症状叶片近照"
            reason = "organ_mismatch"
        else:
            title = "拍摄部位暂不能可靠判断，请补充清晰的症状叶片近照"
            reason = "organ_unavailable" if organ_status == "unavailable" else "organ_uncertain"
        return outcome("needs_leaf_photo", title, reason)
    routing.update(decision="routed", disease_crop_id=crop_id)
    result["status"] = "route_ready"
    return result
