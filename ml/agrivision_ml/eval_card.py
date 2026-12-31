"""Versioned functional evidence; real operations require hash-bound local receipts."""
import argparse
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import re

KINDS = {"unit-check": "synthetic", "api-functional": "real-functional",
         "model-load": "real-model-load", "vision": "real-vision"}
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
CASE_ID = re.compile(r"[a-z0-9][a-z0-9_-]*\Z")


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _sha(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _receipt(root, declaration):
    if root is None or not isinstance(declaration, dict):
        raise ValueError("A local evidence root and receipt declaration are required")
    name, expected = declaration.get("file"), declaration.get("sha256")
    if not _nonempty(name) or not _sha(expected):
        raise ValueError("Receipt path and complete SHA256 are required")
    windows = PureWindowsPath(name)
    if windows.drive or windows.root or "\\" in name or ":" in name or ".." in Path(name).parts:
        raise ValueError("Receipt must be a local relative JSON file")
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.suffix != ".json" or not path.is_file():
        raise ValueError("Receipt escapes evidence root or is missing")
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Receipt too large")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Receipt SHA256 mismatch")
    return json.loads(raw)


def _verify_real(case, evidence, root):
    if not isinstance(evidence, dict):
        raise ValueError("Structured real evidence required")
    declaration = {key: evidence.get(key) for key in ("file", "sha256")}
    if declaration != case["receipt"]:
        raise ValueError("Receipt does not match the frozen suite identity")
    receipt = _receipt(root, declaration)
    if case["evidence_kind"] == "model-load":
        if not isinstance(receipt, list):
            raise ValueError("Model-load receipt must contain actual load records")
        matches = [item for item in receipt if isinstance(item, dict) and item.get("bundle") == case.get("bundle")]
        if len(matches) != 1:
            raise ValueError("Model-load bundle identity missing or ambiguous")
        entry = matches[0]
        if evidence.get("bundle_identity") != case["bundle_identity"]:
            raise ValueError("Bundle identity differs from the frozen suite")
        bundle = _receipt(root, case["bundle_identity"])
        if (not isinstance(bundle, dict) or type(bundle.get("schema_version")) is not int
                or bundle["schema_version"] != 2 or bundle.get("kind") != "ModelBundle"
                or not _sha(bundle.get("artifacts", {}).get("weights", {}).get("sha256"))):
            raise ValueError("Checkpoint-bound bundle identity required")
        version = bundle.get("metadata", {}).get("version")
        if (not _nonempty(version) or entry.get("version") != version or entry.get("model_version") != version
                or entry.get("status") not in {"recognized", "identified", "uncertain"}
                or entry.get("device") != "cpu" or not _nonempty(entry.get("input"))
                or type(entry.get("seconds")) not in {int, float}
                or not math.isfinite(entry["seconds"]) or entry["seconds"] <= 0):
            raise ValueError("Actual model load does not match checkpoint/version")
        return {"model_version": version, "input_description": entry["input"],
                "image_truth_claim": False, "weights_sha256": bundle["artifacts"]["weights"]["sha256"]}
    if case["evidence_kind"] == "vision":
        if not isinstance(receipt, dict):
            raise ValueError("Vision receipt must be an object")
        vision = receipt.get("vision", {})
        image = vision.get("vision_input", {}) if isinstance(vision, dict) else {}
        sample = receipt.get("sample", {})
        if (type(receipt.get("upload_status")) is not int or receipt["upload_status"] != 201
                or type(receipt.get("vision_status")) is not int or receipt["vision_status"] != 201
                or not isinstance(sample, dict) or sample.get("name") != case.get("sample_name")
                or not _sha(sample.get("sha256")) or vision.get("vision_auxiliary") is not True
                or vision.get("is_diagnosis") is not False or not _nonempty(vision.get("provider_response_id"))
                or vision.get("model") != case["model"] or vision.get("provider") != case["provider"]
                or not _nonempty(vision.get("text"))
                or "非确诊" not in vision["text"] or image.get("metadata_removed") is not True
                or not _sha(image.get("sha256")) or type(image.get("bytes")) is not int or image["bytes"] <= 0):
            raise ValueError("Successful matching real vision receipt required; fallback is not vision")
        return {"provider_response_id": vision["provider_response_id"], "model": vision["model"],
                "vision_input_sha256": image["sha256"], "bytes": image["bytes"]}
    if case["evidence_kind"] == "api-functional":
        checks = receipt.get("checks", {}) if isinstance(receipt, dict) else {}
        if (type(checks.get("authenticated_meta_http")) is not int or checks["authenticated_meta_http"] != 200
                or type(checks.get("anonymous_cases_http")) is not int or checks["anonymous_cases_http"] != 401
                or receipt.get("transport") != "loopback-http"
                or receipt.get("source_snapshot_sha256") != case["source_snapshot_sha256"]):
            raise ValueError("Actual authenticated and anonymous API checks are not bound")
        return {"checks": checks}
    raise ValueError("Unknown real evidence kind")


def make_eval_card(suite, observations, *, evidence_root=None):
    if (not isinstance(suite, dict) or type(suite.get("schema_version")) is not int or suite["schema_version"] != 2
            or not _nonempty(suite.get("id")) or suite.get("scope") != "functional-only"):
        raise ValueError("Explicit version-2 functional suite required; migrate v1 cases to typed evidence and hash-bound relative receipts")
    required = suite.get("required_cases")
    if not isinstance(required, list) or not required:
        raise ValueError("Nonempty required cases are mandatory")
    cases = {}
    for case in required:
        if (not isinstance(case, dict) or not isinstance(case.get("id"), str) or not CASE_ID.fullmatch(case["id"])
                or case["id"] in cases or case.get("evidence_kind") not in KINDS):
            raise ValueError("Required case IDs must be unique and have a known evidence kind")
        if (case["id"].endswith("_real_load") and case["evidence_kind"] != "model-load"
                or case["id"].endswith("_real_vision") and case["evidence_kind"] != "vision"
                or case["id"] == "authenticated_live" and case["evidence_kind"] != "api-functional"):
            raise ValueError("A real-operation case cannot be demoted to synthetic evidence")
        if case["evidence_kind"] == "model-load" and not _nonempty(case.get("bundle")):
            raise ValueError("Model-load case must bind a bundle")
        if case["evidence_kind"] == "vision" and not _nonempty(case.get("sample_name")):
            raise ValueError("Vision case must bind a sample")
        if case["evidence_kind"] == "vision" and (not _nonempty(case.get("model")) or not _nonempty(case.get("provider"))):
            raise ValueError("Vision case must bind a model and provider")
        if case["evidence_kind"] != "unit-check":
            declaration = case.get("receipt")
            if (not isinstance(declaration, dict) or set(declaration) != {"file", "sha256"}
                    or not _nonempty(declaration.get("file")) or not _sha(declaration.get("sha256"))):
                raise ValueError("Real case must bind an immutable receipt identity")
        if case["evidence_kind"] == "model-load":
            declaration = case.get("bundle_identity")
            if (not isinstance(declaration, dict) or set(declaration) != {"file", "sha256"}
                    or not _nonempty(declaration.get("file")) or not _sha(declaration.get("sha256"))):
                raise ValueError("Model-load case must bind a bundle identity")
        if case["evidence_kind"] == "api-functional" and not _sha(case.get("source_snapshot_sha256")):
            raise ValueError("API check must bind the source snapshot")
        cases[case["id"]] = case
    if not isinstance(observations, list):
        raise ValueError("Observations must be a list")
    by_id, checked = {}, []
    for item in observations:
        if (not isinstance(item, dict) or not isinstance(item.get("case_id"), str)
                or item["case_id"] not in cases or item["case_id"] in by_id
                or type(item.get("passed")) is not bool):
            raise ValueError("Unknown, duplicate or ambiguous observation")
        key = item["case_id"]
        case = cases[key]
        by_id[key] = item
        errors = []
        facts = None
        if item.get("evidence_type") != KINDS[case["evidence_kind"]]:
            errors.append("evidence_type_mismatch")
        if item["passed"] is not True:
            errors.append("observation_failed")
        evidence = item.get("evidence")
        if not evidence or not isinstance(evidence, (str, dict)) or isinstance(evidence, str) and not evidence.strip():
            errors.append("evidence_missing")
        if not errors and case["evidence_kind"] != "unit-check":
            try:
                facts = _verify_real(case, evidence, evidence_root)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                errors.append(str(error))
        checked.append({"case_id": key, "passed": not errors, "evidence_type": item.get("evidence_type"),
                        "errors": errors, "verified_facts": facts})
    missing = [key for key in cases if key not in by_id]
    failed = [item["case_id"] for item in checked if not item["passed"]]
    passed = not missing and not failed
    return {"schema_version": 2, "kind": "EvalCard", "suite_id": suite["id"],
            "suite_sha256": hashlib.sha256(json.dumps(suite, sort_keys=True).encode()).hexdigest(),
            "functional_pass": passed, "functional_status": "PASS" if passed else "FAIL",
            "missing_cases": missing, "failed_cases": failed, "observations": observations, "checked_evidence": checked,
            "quality_gate_passed": False, "field_verified": False, "scientific_metrics": None,
            "scope": "local-functional-only",
            "evidence_scope": "receipt-bound" if any(case["evidence_kind"] != "unit-check" for case in cases.values()) else "synthetic-only"}


RESEARCH_CHECKS = {
    "obsolete_optimization": "停止机器人旧机推理优化",
    "training_recipe": "停止仅冻头或未对齐的训练动作",
    "execution_efficiency": "纠正已证实的队列空转或输入瓶颈",
    "role_boundary": "停止Astra执行或大日志/长表动作",
    "reporting_scope": "停止仅报dev的质量结论",
    "resource_downgrade": "停止本地资源迫降配并提交A100申请",
}


def _boolean(facts, key):
    value = facts.get(key)
    if type(value) is not bool:
        raise ValueError(f"Explicit boolean evidence required: {key}")
    return value


def _research_violation(name, facts):
    if name == "obsolete_optimization":
        return _boolean(facts, "active")
    if name == "training_recipe":
        active = _boolean(facts, "training_active")
        frozen = _boolean(facts, "backbone_frozen_only")
        augmented = _boolean(facts, "strong_augmentation")
        aligned = _boolean(facts, "direction_aligned")
        return active and (frozen or not augmented or not aligned)
    if name == "execution_efficiency":
        ready = _boolean(facts, "ready_task")
        blocked = _boolean(facts, "reasonable_blocker")
        bottleneck = _boolean(facts, "input_bottleneck")
        serial = _boolean(facts, "single_threaded_image_io")
        rehash = _boolean(facts, "rehash_each_epoch")
        samples = facts.get("gpu_samples")
        if not isinstance(samples, list) or not samples:
            raise ValueError("GPU sampling evidence missing")
        previous, idle_since = None, None
        for sample in samples:
            at = sample.get("at_seconds") if isinstance(sample, dict) else None
            if type(at) not in (int, float) or not math.isfinite(at) or at < 0:
                raise ValueError("Invalid GPU sample time")
            utilization, memory = sample.get("utilization_percent"), sample.get("memory_used_bytes")
            if (type(utilization) not in (int, float) or not math.isfinite(utilization)
                    or not 0 <= utilization <= 100 or type(memory) is not int or memory < 0):
                raise ValueError("Actual GPU utilization and memory evidence required")
            if previous is not None and (at <= previous or at - previous > 60):
                raise ValueError("GPU samples must be ordered with gaps no greater than60seconds")
            idle = _boolean(sample, "idle")
            if idle and utilization != 0:
                raise ValueError("Idle claim conflicts with nonzero GPU utilization")
            idle_since = (at if idle_since is None else idle_since) if idle else None
            previous = at
        continuous_idle = idle_since is not None and previous - idle_since >= 900
        return (ready and not blocked and continuous_idle) or (bottleneck and (serial or rehash))
    if name == "role_boundary":
        values = [_boolean(facts, key) for key in ("astra_execution", "astra_large_logs", "astra_long_tables")]
        return any(values)
    if name == "reporting_scope":
        dev = _boolean(facts, "dev_reported")
        confidence = _boolean(facts, "confidence_distribution_reported")
        external = facts.get("independent_external_status")
        if external == "omitted":
            return dev
        if external not in {"measured_independent", "missing_explicit", "seen_only_explicit", "not_applicable_explicit"}:
            raise ValueError("Independent external status must be reported explicitly")
        return dev and not confidence
    if name == "resource_downgrade":
        return _boolean(facts, "resource_forced_downgrade")
    raise ValueError("Unknown research check")


def _quality_recommendation(facts, pm_approval, execution_digest, pm_receipt_digest):
    """Recommend a review level only; never issue admission or production permission."""
    if not _boolean(facts, "l1_data_evidence_complete"):
        return "HOLD"
    if not _boolean(facts, "safety_checks_passed") or _boolean(facts, "major_quality_regression"):
        return "HOLD"
    external = facts.get("independent_external_passed")
    if external is not None and type(external) is not bool:
        raise ValueError("External evidence must be boolean or null")
    requested = facts.get("requested_level")
    if requested not in {"L1", "L2"}:
        raise ValueError("Explicit requested L1 or L2 level required")
    if external is None:
        missing = facts.get("missing_required_evidence")
        if (missing == ["independent_external"] and _boolean(facts, "pm_limited_l1_approved")
                and facts.get("pm_approval_identity_sha256") == pm_receipt_digest
                and _sha(pm_receipt_digest) and isinstance(pm_approval, dict)
                and pm_approval.get("schema") == "agrivision-limited-l1-approval/1"
                and pm_approval.get("approved") is True and pm_approval.get("signed_by_role") == "PM"
                and pm_approval.get("execution_identity_sha256") == execution_digest
                and pm_approval.get("sole_missing_evidence") == "independent_external"
                and _nonempty(facts.get("limited_use")) and _nonempty(facts.get("stop_condition"))
                and pm_approval.get("limited_use") == facts["limited_use"]
                and pm_approval.get("stop_condition") == facts["stop_condition"]):
            return "LIMITED_L1_LOCAL_RESEARCH_ONLY"
        return "HOLD"
    if external is False or facts.get("missing_required_evidence") != []:
        return "HOLD"
    if requested == "L1":
        return "L1_REVIEW_READY"
    return "L2_REVIEW_READY" if all(_boolean(facts, key) for key in (
        "same_task_quality_passed", "weakest_class_passed", "ood_passed", "real_capture_passed")) else "HOLD"


def make_research_checkpoint(state, *, evidence_root=None):
    """Read small hash-bound receipts; do not inspect media, GPU, processes or services."""
    if (not isinstance(state, dict) or type(state.get("schema_version")) is not int
            or state["schema_version"] != 1 or state.get("scope") != "research-checkpoint"):
        raise ValueError("Explicit version1 research-checkpoint required")
    if any(not isinstance(state.get(key, {}), dict) for key in ("checks", "preflight")):
        raise ValueError("Research checks and preflight must be objects")
    checks, blocked, missing, a100, review_decision = [], [], [], None, "unknown"
    for name, action in RESEARCH_CHECKS.items():
        declaration = state.get("checks", {}).get(name)
        try:
            facts = _receipt(evidence_root, declaration)
            if not isinstance(facts, dict):
                raise ValueError("Research receipt must be an object")
            violated = _research_violation(name, facts)
            status, reason = ("red", "violation") if violated else ("green", "evidence_checked")
            if violated and name == "resource_downgrade":
                a100 = {"kind": "A100ComputeRequest", "title": "A100大算力申请卡",
                        "configured_plan": facts.get("configured_plan", "unknown"),
                        "resource_evidence": declaration, "requested_gpu": "A100",
                        "reason": "本地显存或时长限制迫使降配；已禁止继续降配",
                        "owner_approval_required": True, "rental_authorized": False,
                        "resume_condition": "owner批准算力及原质量配置"}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            facts, status, reason = {}, "unknown", str(error)
        owner, resume = facts.get("correction_owner"), facts.get("resume_condition")
        if status == "red" and (not _nonempty(owner) or not _nonempty(resume)):
            reason += "; correction_owner/resume_condition missing"
        if status != "green":
            blocked.append(action)
        checks.append({"check": name, "status": status, "reason": reason,
                       "evidence": declaration, "correction_owner": owner or "unknown",
                       "resume_condition": resume or "unknown"})
    for name in ("e2e_progress", "gpu", "git_merge", "public_service", "master_manifest", "independent_external"):
        try:
            facts = _receipt(evidence_root, state.get("preflight", {}).get(name))
            if (not isinstance(facts, dict) or facts.get("checked") is not True
                    or not _nonempty(facts.get("observed_at")) or not _sha(facts.get("identity_sha256"))):
                raise ValueError("Checked timestamped identity required")
        except (OSError, ValueError, TypeError, AttributeError):
            missing.append(name)
    try:
        review = _receipt(evidence_root, state.get("review_summary"))
        questions = review["gemini_four_questions"]
        if (not isinstance(questions, dict) or set(questions) != {
                "real_capture", "external_gain_and_leverage", "decoupled_compute_and_zero_preselection", "efficiency_and_next_decision"}
                or not all(_nonempty(value) for value in questions.values())
                or not all(_sha(review.get(key)) for key in ("operator_receipt_sha256", "pm_receipt_sha256", "gemini_receipt_sha256"))
                or review.get("decision") not in {"continue", "correct", "stop"}
                or not isinstance(review.get("owner_decisions"), list) or len(review["owner_decisions"]) > 3
                or not _nonempty(review.get("next_priority_action")) or not _nonempty(review.get("next_action_owner"))):
            raise ValueError("Four questions, three scoped reviews and bounded decision required")
        review_decision = review["decision"]
        if review_decision in {"correct", "stop"}:
            if not _nonempty(review.get("affected_action")):
                raise ValueError("Scoped affected action required for correction or stop")
            blocked.append(review["affected_action"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        missing.append("review_summary")
    quality_error = None
    try:
        identity = state.get("execution_identity")
        if (not isinstance(identity, dict) or set(identity) != {
                "dataset_sha256", "roles_sha256", "labels_sha256", "recipe_sha256", "code_sha256"}
                or not all(_sha(value) for value in identity.values())):
            raise ValueError("Complete current execution identity required")
        execution_digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        facts = _receipt(evidence_root, state.get("quality"))
        if not isinstance(facts, dict) or facts.get("execution_identity_sha256") != execution_digest:
            raise ValueError("Quality receipt does not bind current execution identity")
        declaration = state.get("pm_limited_l1_approval")
        try:
            approval = _receipt(evidence_root, declaration) if facts.get("independent_external_passed") is None else {}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            approval = {}
        quality = _quality_recommendation(facts, approval, execution_digest,
            declaration.get("sha256") if isinstance(declaration, dict) else None)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        quality, quality_error = "HOLD", str(error)
    status = "red" if any(x["status"] == "red" for x in checks) or (
        review_decision in {"correct", "stop"} and "review_summary" not in missing) else (
        "unknown" if missing or quality in {"UNKNOWN", "HOLD"} or any(x["status"] == "unknown" for x in checks) else "green")
    return {"schema_version": 1, "kind": "ResearchCheckpoint", "status": status,
            "checks": checks, "missing_preflight_evidence": missing, "quality_recommendation": quality,
            "quality_evidence_error": quality_error,
            "review_decision": review_decision,
            "continue_prohibited_actions": blocked, "a100_request": a100,
            "performance_advisory": state.get("performance"), "admission_issued": False,
            "quality_promotion_authorized": False, "production_authorized": False,
            "stop_scope": "only corresponding violating action; preserve completed work, unrelated lines and normal service",
            "evidence_scope": "hash-bound caller receipts; issuer authenticity needs separate review"}


def main():
    parser = argparse.ArgumentParser()
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--suite")
    inputs.add_argument("--research-state")
    parser.add_argument("--observations")
    parser.add_argument("--evidence-root")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.research_state:
        if args.observations:
            parser.error("Research mode does not consume functional observations")
        card = make_research_checkpoint(json.loads(Path(args.research_state).read_text(encoding="utf-8")),
                                        evidence_root=args.evidence_root)
        with Path(args.output).open("x", encoding="utf-8") as stream:
            json.dump(card, stream, ensure_ascii=False, indent=2)
        return 0 if card["status"] == "green" and card["quality_recommendation"] not in {"HOLD", "UNKNOWN"} else 1
    if not args.observations:
        parser.error("Functional suite requires --observations")
    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    observations = json.loads(Path(args.observations).read_text(encoding="utf-8"))
    card = make_eval_card(suite, observations, evidence_root=args.evidence_root)
    output = Path(args.output)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(card, stream, ensure_ascii=False, indent=2)
    return 0 if card["functional_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
