"""Summarize per-image evidence without averaging classification probabilities."""

from .auto_routing import stop_reason


def leaf_stop(result):
    """The stop reason of one image's needs_leaf_photo result.

    Before routing records and stop reasons existed, a photo only stopped here
    after a declared or recognised non-leaf organ, so such a record is read as
    "not a leaf". It is never read as an unverified organ check.
    """
    if result["status"] != "needs_leaf_photo":
        return None
    return result["stop_reason"] or "organ_not_leaf"


def outside_scope(result):
    candidates = result.get("candidates") or []
    crop = result.get("crop") or "wheat"
    return result.get("rejection_reason") in {"ood", "rejection_label", "organ_mismatch"} or bool(
        candidates and candidates[0]["id"] in {crop + "_other", crop + "_unknown"}
    )


def aggregate_images(case):
    images = case.get("images") or []
    if not images:
        return {}
    versions = {
        item["image_id"]: item
        for item in case.get("versions", [])
        if item.get("image_id")
    }
    results = []
    for index, image in enumerate(images, 1):
        image_id = image.get("id", f"legacy-{index}")
        prediction = versions.get(image_id)
        if prediction is None:
            prediction = case if len(images) == 1 else {}
        candidates = prediction.get("candidates") or []
        results.append(
            {
                "image_id": image_id,
                "image_index": index,
                "crop": image.get("crop") or prediction.get("crop") or case.get("crop"),
                "stage": next(
                    (
                        stage
                        for stage in (
                            image.get("stage"),
                            prediction.get("stage"),
                            case.get("stage"),
                        )
                        if stage and stage != "不清楚"
                    ),
                    case.get("stage", "不清楚"),
                ),
                "status": prediction.get("status", "pending"),
                "title": prediction.get("title", "历史图片尚缺独立识别记录"),
                "disease_id": prediction.get("disease_id"),
                "candidates": candidates[:3],
                "model_version": prediction.get("model_version"),
                "experimental": bool(prediction.get("experimental")),
                "quality_issues": image.get("quality", {}).get("issues", []),
                "organ": image.get("organ", "unknown"),
                "organ_source": image.get("organ_source", "unspecified"),
                "rejection_reason": prediction.get("rejection_reason"),
                "ood": prediction.get("ood"),
                "routing": prediction.get("routing"),
                # Each image keeps its own reason; a group is not described by one image's reason.
                "stop_reason": stop_reason(prediction.get("routing")),
                "decision_policy": prediction.get("decision_policy"),
                "confidence_passed": prediction.get("confidence_passed"),
            }
        )
        if prediction.get("expert_called") is not None:
            results[-1]["expert_called"] = prediction["expert_called"]
        if prediction.get("manual_trial") is not None:
            results[-1]["manual_trial"] = prediction["manual_trial"]
        if prediction.get("prediction_type") == "lesion_detection":
            results[-1].update({key: prediction[key] for key in (
                "prediction_type", "detections", "box_format", "image_width", "image_height"
            ) if key in prediction})
    model_versions = sorted(
        {item["model_version"] for item in results if item["model_version"]}
    )
    supported = [
        item
        for item in results
        if item["status"] == "identified" and item["disease_id"]
    ]
    healthy = [
        item
        for item in results
        if item["status"] == "identified"
        and not item["disease_id"]
        and item["candidates"]
        and item["candidates"][0]["id"] == "healthy"
    ]
    unresolved = [
        item for item in results if item not in supported and item not in healthy
    ]
    hypotheses = {}
    for item in supported:
        entry = hypotheses.setdefault(
            item["disease_id"],
            {
                "disease_id": item["disease_id"],
                "name": item["candidates"][0]["name"]
                if item["candidates"]
                else item["title"].removeprefix("疑似"),
                "image_indices": [],
            },
        )
        entry["image_indices"].append(item["image_index"])
    steps = [
        "补拍有症状叶片的正面、背面与整株照片",
        "补充症状出现时间、田间分布和近期施药或施肥情况",
    ]
    disease_id = None
    if len({item["crop"] for item in results}) > 1:
        status, outcome = "uncertain", "mixed_crops"
        title = "照片包含不同作物，请分别识别"
        summary = "照片已收到，但存在不同作物记录，不能把它们合并判断。"
        steps = ["按作物分别建立识别记录，保留各自的种植情况"]
    elif len(model_versions) > 1:
        status, outcome = "uncertain", "mixed_model_versions"
        title = "照片使用了不同版本模型，需要统一核对"
        summary = "照片已收到，各张识别使用的模型版本不同，暂不合并结论。"
        steps = ["使用同一版本模型重新识别后再比较，原始结果继续保留"]
    elif len(hypotheses) > 1:
        status, outcome = "uncertain", "different_hypotheses"
        title = "不同照片提示不同病害，需要进一步核对"
        summary = (
            "照片已收到。"
            + "；".join(
                "第"
                + "、".join(map(str, item["image_indices"]))
                + "张提示疑似"
                + item["name"]
                for item in hypotheses.values()
            )
            + "。这些是不同照片的初步线索，不自动选取一种病害。"
        )
        # 不同照片可以确实呈现不同病害；这并不代表照片缺失或画质失败。
        # 先核对各自的采集对象与症状，只有逐图质量失败时才提出明确补拍原因。
        steps = [
            "确认照片是否来自同一株或同一块田，分别记录各张照片的采集位置",
            "按每张照片的初步线索核对对应症状，不自动合并为同一种病害",
            "可补充症状出现时间、田间分布和近期施药或施肥情况",
        ]
        for item in unresolved:
            if item["status"] == "needs_retake":
                reason = "、".join(item["quality_issues"]) or "画质未通过检查"
                steps.append(f"第{item['image_index']}张：{reason}，方便时补拍清晰照片")
    elif hypotheses:
        hypothesis = next(iter(hypotheses.values()))
        disease_id = hypothesis["disease_id"]
        status = "identified"
        outcome = "partial_support" if unresolved or healthy else "consistent_support"
        title = "疑似" + hypothesis["name"]
        summary = (
            "照片已收到。第"
            + "、".join(map(str, hypothesis["image_indices"]))
            + "张的识别模型初步提示疑似"
            + hypothesis["name"]
            + "。"
        )
        if healthy:
            summary += f"另有 {len(healthy)} 张未见已支持病害的明显特征。"
        if unresolved:
            # A photo stopped only by the unverified organ check needs no other photo;
            # it is named apart from the ones that are still unresolved or need a retake.
            unverified = [item for item in unresolved if leaf_stop(item) == "organ_not_model_certified"]
            pending = [item for item in unresolved if item not in unverified]
            if unverified:
                summary += f"另有 {len(unverified)} 张暂无法验证叶片，未进入病害识别，不需要因此补拍。"
            if pending:
                summary += (
                    f"仍有 {len(pending)} 张未判明或需要补拍，不能代表整组均已确认。"
                )
        steps = []
    elif healthy and not unresolved:
        status, outcome = "identified", "healthy_reference"
        title = "已处理照片未见已支持病害的明显特征"
        summary = f"照片已收到。{len(healthy)} 张照片未见本版已支持病害的明显特征，不能据此排除其他病害或非病害原因。"
        steps = ["继续观察叶片和植株的变化；若仍发现异常，可以描述具体表现以核对本版尚未覆盖的原因"]
    else:
        statuses = {item["status"] for item in results}
        if statuses == {"needs_retake"}:
            status, outcome, title = (
                "needs_retake",
                "quality_check_failed",
                "需要更清晰的症状照片",
            )
            summary = "照片已收到，但画质检查未通过，需要补拍后再识别。"
            steps = list(
                dict.fromkeys(
                    [reason for item in results for reason in item["quality_issues"]]
                    + steps
                )
            )
        elif statuses == {"awaiting_crop_confirmation"}:
            status, outcome = "awaiting_crop_confirmation", "crop_confirmation_pending"
            title = results[0]["title"] if len(results) == 1 else "已识别作物，确认后开始识别病害"
            summary = "照片已收到，已识别作物；确认后才调用病害模型。"
            steps = ["确认照片中的作物后识别；识别不符时可更换作物"]
        elif statuses == {"needs_crop_confirmation"}:
            status, outcome, title = "needs_crop_confirmation", "crop_confirmation_needed", "请核对照片中的作物"
            summary = "照片已收到，作物尚未可靠确认，未调用病害模型。"
            steps = ["核对结果中的候选作物；识别不符时可以更正作物"]
        elif statuses == {"needs_leaf_photo"}:
            status, outcome = "needs_leaf_photo", "leaf_photo_needed"
            # Only an image whose own stop reason is the unverified organ check is excused
            # from a retake; an older record or a non-leaf photo in the same group still is not.
            unverified = [item for item in results if leaf_stop(item) == "organ_not_model_certified"]
            if len(unverified) == len(results):
                outcome = "organ_not_verified"
                title = results[0]["title"] if len(results) == 1 else "当前暂无法验证照片部位，病害识别暂不可用"
                summary = "照片已收到，本次未进入叶片病症模型。" + title + "。"
                # An unvalidated organ check is not a reason to ask for another photo.
                steps = ["可先确认或更正作物，继续描述症状并查阅资料"]
            else:
                # One photo keeps its own reason; a group is described per photo below.
                title = results[0]["title"] if len(results) == 1 else (
                    "部分照片暂无法验证叶片，其余照片需要清晰的症状叶片近照" if unverified
                    else "请补充清晰的症状叶片近照")
                summary = "照片已收到，本次未进入叶片病症模型。" + title + "。"
                steps = []
                for item in unverified:
                    steps.append(f"第{item['image_index']}张暂无法验证叶片，不需要因此补拍，可先确认或更正作物")
                for item in results:
                    if item not in unverified:
                        steps.append(f"第{item['image_index']}张对准有症状的叶片拍摄近照，保持自然光和清晰对焦；整株或果实照片可裁剪出叶片部分后重新上传")
        elif statuses == {"unsupported_crop_disease"}:
            status, outcome = "unsupported_crop_disease", "disease_model_unavailable"
            title = results[0]["title"] if len(results) == 1 else "当前作物的病害模型尚未就绪"
            summary = "照片已保存，已取得作物线索，本版尚无可用的对应病害模型。"
            steps = ["可继续描述症状，查阅资料或询问下一步观察建议"]
        elif statuses == {"needs_model"}:
            status, outcome, title = (
                "needs_model",
                "model_unavailable",
                "当前作物的识别模型尚未就绪",
            )
            summary = "照片已保存，当前作物还没有可用的识别模型。"
            steps = ["可先描述症状并查阅资料，或使用已接入模型的作物进行测试"]
        elif statuses == {"model_error"}:
            status, outcome, title = (
                "model_error",
                "service_error",
                "本次识别服务暂时出错",
            )
            summary = "照片已保存，识别服务暂时出错；这不表示没有病害。"
            steps = ["稍后重试识别，期间可先补充症状描述"]
        elif unresolved and all(
            item.get("rejection_reason") in {"crop_ood", "crop_ood_uncalibrated"} for item in unresolved
        ):
            # The crop model could not place the photo: say so instead of a generic disease verdict.
            status, outcome = "uncertain", "crop_out_of_scope"
            title = results[0]["title"] if len(results) == 1 else "照片可能不是本版支持的作物，或不是植物"
            summary = "照片已收到，但可能不是本版支持的作物或不是植物，未调用病害模型。"
            steps = ["重新拍摄单一的作物叶片，或裁剪出叶片部分后上传；也可以手动选择作物"]
        else:
            other = any(outside_scope(item) for item in unresolved)
            status, outcome, title = (
                "uncertain",
                "outside_supported_scope" if other else "low_confidence",
                "暂未形成可靠的病害判断",
            )
            summary = (
                "照片已收到，当前症状可能不在本版支持范围内，暂不判断具体病害。"
                if other
                else "照片已收到，目前还没有可靠的病害判断，请结合逐张回执继续核对。"
            )
            if healthy:
                summary += f"其中 {len(healthy)} 张未见已支持病害特征，其余照片仍待判断，不能把整组判为健康。"
            if all(item.get("rejection_reason") == "organ_mismatch" for item in unresolved):
                title = "本版病症模型用于清晰叶片近照"
                summary = "照片已保存。你选择的是果实、根或整株，本版未调用叶片病症模型。"
                steps = ["可补充清晰叶片近照，或描述其他部位的症状继续询问"]
    evidence = {
        "outcome": outcome,
        "summary": summary,
        "total_images": len(results),
        "supported_images": len(supported),
        "healthy_reference_images": len(healthy),
        "unresolved_images": len(unresolved),
        "hypotheses": list(hypotheses.values()),
        "image_results": results,
        "next_steps": steps,
        "score_policy": "per-image-only; no probability averaging or majority vote",
        "review_needed": bool(unresolved),
    }
    return {
        "status": status,
        "title": title,
        "disease_id": disease_id,
        "candidates": results[0]["candidates"] if len(results) == 1 else [],
        "model_version": model_versions[0] if len(model_versions) == 1 else None,
        "experimental": any(item["experimental"] for item in results),
        "evidence": evidence,
    }
