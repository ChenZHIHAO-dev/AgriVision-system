"""Decide photo routing from model evidence; no crop or organ guessed from the UI."""

from .crops import CROP_NAMES

ORGAN_NAMES = {"leaf": "叶片", "edible_organ": "果实或根", "whole_plant": "整株"}
# 普通用户确认作物后、叶片验证未开放时的提示语，以决策者裁定的版本为准。
# 产品负责人建议过更长的说法，是否采用待决策者确认；需要更换时只改这里。
UNVERIFIED_LEAF_CONFIRMED = "已确认{crop}，当前暂无法验证叶片，病害识别暂不可用"
UNVERIFIED_LEAF_UNCONFIRMED = "当前暂无法验证叶片，病害识别暂不可用；可先确认照片中的作物"
UNRECOGNIZED_LABELS = {"other", "unknown"}
# The organ head is not validated yet. Its silence is not evidence of a non-leaf
# photo, so it is reported apart from an explicit non-leaf decision.
STOP_REASONS = {
    "crop_service_error": "crop_service_error",
    "crop_model_unavailable": "crop_model_unavailable",
    "crop_ood_uncalibrated": "crop_out_of_scope",
    "crop_ood": "crop_out_of_scope",
    "crop_uncertain": "crop_not_confirmed",
    "crop_rejection_label": "crop_out_of_scope",
    "crop_mismatch": "crop_not_confirmed",
    # No expert, a disabled expert and an expert this caller may not load are different states.
    "expert_not_found": "expert_not_found",
    "expert_disabled": "expert_disabled",
    "expert_not_permitted": "expert_not_permitted",
    "expert_unreadable": "expert_unreadable",
    "organ_mismatch": "organ_not_leaf",
    "organ_unavailable": "organ_not_model_certified",
    "organ_uncertain": "organ_not_model_certified",
    "auto_routing_disabled": "awaiting_user_confirmation",
}


def stop_reason(routing):
    """Why a routing record stopped, or None when it reached a disease expert.

    Records written before stop reasons existed are mapped from their decision.
    A record without routing, or with an old decision that has no mapping, has
    no stop reason; `evidence.leaf_stop` names the one case that can be inferred.
    """
    if not routing:
        return None
    return routing.get("stop_reason", STOP_REASONS.get(routing.get("decision")))


def routing_decision(recognition, registry, *, override=None, label_names=None, expected_crop=None,
                     selective_leaf_labels=None, auto=True, organ_override=None, preserve_crop_rejection=False):
    data = recognition if isinstance(recognition, dict) else recognition.model_dump()
    candidates = [item for item in data.get("candidates", []) if item["id"] not in UNRECOGNIZED_LABELS]
    crop_id = override or (data.get("crop_id") if data.get("status") == "recognized" else None)
    names = {**CROP_NAMES, **(label_names or {}), **{item["id"]: item["name"] for item in candidates}}
    organ = data.get("organ", "unknown")
    organ_status = data.get("organ_status", "unavailable")
    organ_source = data.get("organ_source", "unavailable")
    if selective_leaf_labels is not None and crop_id not in selective_leaf_labels:
        organ, organ_status, organ_source = "unknown", "unvalidated", "unavailable"
    # A legacy crop model has no organ head. Its crop confidence cannot supply
    # missing organ evidence, including after a manual crop correction.
    certified = organ_status == "recognized" and organ_source == "model"
    non_leaf = certified and organ in {"edible_organ", "whole_plant"}
    if not certified:
        organ = "unknown"
    model_organ = {"model_organ": organ, "model_organ_status": organ_status}
    # A local administrator's explicit leaf confirmation names the request that
    # may go on without the crop model's answer.
    leaf_confirmation = organ_override == "leaf" and bool(override)
    # Only that confirmation may stand in for an unvalidated organ head. It never
    # overrides a model decision that it is not a leaf, and never downgrades a
    # leaf the organ check has already certified.
    leaf_confirmed = leaf_confirmation and not certified
    if leaf_confirmed:
        organ, organ_status, organ_source = "leaf", "user_confirmed", "user_confirmed"
    routing = {
        "crop_id": crop_id,
        "crop_name": names.get(crop_id, "作物待确认"),
        "crop_source": "user_confirmed" if override else "model",
        # The model's own crop prediction stays traceable after a manual choice.
        "crop_candidates": candidates[:2],
        "crop_score": candidates[0]["score"] if candidates else None,
        "crop_model_version": data.get("model_version"),
        "organ": organ,
        "organ_name": "叶片" if leaf_confirmed else ORGAN_NAMES.get(organ, "部位待判断"),
        "organ_source": organ_source,
        "organ_status": organ_status,
        "organ_score": None if leaf_confirmed else data.get("organ_score"),
        "organ_verified": certified and not leaf_confirmed,
    }
    if leaf_confirmed:
        routing.update(model_organ)
    if data.get("ood") is not None:
        routing["crop_ood"] = data["ood"]
    result = {"routing": routing, "organ": organ, "status": "uncertain", "title": "照片已收到，暂未形成可靠判断",
              "candidates": [], "disease_id": None, "model_version": None, "expert_called": False,
              "experimental": bool(data.get("experimental"))}

    def outcome(status, title, reason):
        routing.update(decision=reason, stop_reason=STOP_REASONS[reason])
        result.update(status=status, title=title, rejection_reason=reason)
        return result

    # A named crop does not stand in for a crop model that failed: the stop names
    # the failure instead of the unverified leaf check. Only an administrator's
    # request with a leaf confirmation goes on.
    if (preserve_crop_rejection or not leaf_confirmation) and data.get("status") == "service_error":
        return outcome("model_error", "作物识别暂时不可用，照片已保存", "crop_service_error")
    if (preserve_crop_rejection or not leaf_confirmation) and data.get("status") == "model_unavailable":
        return outcome("needs_model", "作物识别模型尚未就绪，照片已保存", "crop_model_unavailable")
    if preserve_crop_rejection and (data.get('candidates') or [{}])[0].get('id') in UNRECOGNIZED_LABELS:
        return outcome("uncertain", "照片不属于本版可确认的作物范围，人工选择不替代未知校验", "crop_rejection_label")
    if data.get("ood") is not None:
        # 尚未覆盖（有意延后）：一张照片里多种作物的检测；独立于作物模型的非植物检查
        # （目前只靠作物模型的未知拒识，手动选择作物后即被跳过）；裁剪工具（只有提示文字）。
        evidence = data["ood"]
        if override and not preserve_crop_rejection:
            # A manual crop choice replaces the crop judgement, including its
            # out-of-scope check; the evidence is kept above for traceability.
            routing["crop_ood_skipped"] = True
        else:
            if (not isinstance(evidence, dict) or evidence.get("status") != "calibrated"
                    or type(evidence.get("rejected")) is not bool):
                return outcome("uncertain", "本版作物未知校验尚未就绪，照片已保存", "crop_ood_uncalibrated")
            if evidence["rejected"] or data.get("rejection_reason") == "ood":
                return outcome("uncertain", "照片可能不是本版支持的作物，或不是植物。请重新拍摄或裁剪出单一的作物叶片", "crop_ood")
    if not crop_id:
        return outcome("needs_crop_confirmation", "暂不能确认作物，请从列表中选择照片中的作物", "crop_uncertain")
    if expected_crop and crop_id != expected_crop:
        return outcome("needs_crop_confirmation", "这张照片可能属于另一种作物，请分别建立记录", "crop_mismatch")
    if crop_id not in CROP_NAMES or registry.metadata(crop_id) is None:
        explain = getattr(registry, "unavailable_reason", None)
        if not callable(explain):
            reason = "expert_not_found" if registry.metadata(crop_id) is None else "expert_disabled"
        else:
            reason = explain(crop_id)
        return outcome("unsupported_crop_disease", "暂不支持" + routing["crop_name"] + "的病害识别，可继续描述症状", reason)
    if organ != "leaf":
        if non_leaf:
            title = "识别到" + ORGAN_NAMES[organ] + "，请补拍或裁剪出清晰的症状叶片近照"
            reason = "organ_mismatch"
        else:
            # An unvalidated organ head has not judged the photo; the stop is named.
            title = (UNVERIFIED_LEAF_CONFIRMED if override else UNVERIFIED_LEAF_UNCONFIRMED).format(
                crop=routing["crop_name"])
            reason = "organ_unavailable" if organ_status == "unavailable" else "organ_uncertain"
        return outcome("needs_leaf_photo", title, reason)
    # Automatic delivery needs its own switch; an explicit user confirmation is the formal path.
    if not auto and not override:
        routing.update(expert_ready=True)
        return outcome("awaiting_crop_confirmation", "已识别为" + routing["crop_name"] + "，确认后开始识别病害", "auto_routing_disabled")
    routing.update(decision="routed", stop_reason=None, expert_ready=True, disease_crop_id=crop_id)
    result["status"] = "route_ready"
    return result
