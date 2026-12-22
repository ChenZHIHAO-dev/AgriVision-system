"""受控入口与只读诊断共用的逐行开发资格；不改清单、不读图片、不签发。"""
import hashlib
import json
from collections import Counter
from pathlib import Path

from .source_rights import LOCAL_ANALYSIS, RESEARCH_SCOPES, covers, digest, source_rights


ACCEPTED = ("accepted_proxy", "verified")
CHECKS = ("quality_ok", "review_evidence_sufficient", "review_rule_passed", "no_unresolved_opposition",
          "no_unresolved_conflict", "label_in_class_table", "organ_matches")
LABEL_EVIDENCE = ("machine_blind_vote_proxy", "expert_verified", "verified")
EXCLUDED_MAIZE_SOURCES = ("plantwild", "plantwild_v1", "leafnet2-main")
DEVELOPMENT_BINDING_KEYS = ("rows", "selected_sample_ids", "rights_identity", "missing_labels")


def validate_development_identity(audit):
    """校验报告中的实际选入身份与分母摘要；旧报告或残缺身份不作为可比较输入。"""
    if not isinstance(audit, dict) or any(key not in audit for key in (
            *DEVELOPMENT_BINDING_KEYS, "denominator_sha256", "ok", "original_rows", "selected_rows", "excluded_rows")):
        raise ValueError("缺少有效开发分母或选入身份")
    selected, decisions = audit["selected_sample_ids"], audit["rows"]
    if (not isinstance(selected, list) or not selected or any(not isinstance(item, str) or not item for item in selected)
            or len(set(selected)) != len(selected) or not isinstance(decisions, list) or not decisions
            or audit["missing_labels"] != []):
        raise ValueError("开发选入身份无效或缺少目标类")
    try:
        identifiers = [row["sample_id"] for row in decisions]
        included = [row["sample_id"] for row in decisions if row["included"] is True]
    except (TypeError, KeyError):
        raise ValueError("逐行开发分母不完整") from None
    if (any(not isinstance(sample, str) or not sample for sample in identifiers)
            or len(set(identifiers)) != len(identifiers) or sorted(included) != sorted(selected)
            or any(type(row.get("included")) is not bool or not isinstance(row.get("reasons"), list)
                   or (row["included"] and row["reasons"]) or (not row["included"] and not row["reasons"])
                   for row in decisions)):
        raise ValueError("逐行开发分母与选入ID不一致")
    counts = (audit["original_rows"], audit["selected_rows"], audit["excluded_rows"])
    if (audit["ok"] is not True or not isinstance(audit["rights_identity"], dict)
            or any(type(count) is not int for count in counts)
            or counts != (len(decisions), len(selected), len(decisions) - len(selected))):
        raise ValueError("开发资格状态或原始/合格/排除分母无效")
    binding = {key: audit[key] for key in DEVELOPMENT_BINDING_KEYS}
    if audit["denominator_sha256"] != digest(binding):
        raise ValueError("开发分母哈希不匹配")
    included_rows = [row for row in decisions if row["included"]]
    if any(not isinstance(row.get("label"), str) or not row["label"] for row in included_rows):
        raise ValueError("逐类开发分母缺少标签身份")
    return {"denominator_sha256": audit["denominator_sha256"], "selected_sample_ids": sorted(selected),
            "class_denominators": dict(sorted(Counter(row["label"] for row in included_rows).items()))}


def qualify_development(rows, labels, *, root, line, crop):
    """返回逐行裁决、实际选中ID、缺类和绑定哈希；资格不足只报告，由执行/导出入口拒绝。"""
    root = Path(root).resolve()
    development = [row for row in rows if row["split"] == "val"]
    rights = source_rights(root, development, line)
    cache, evidence_cache, decisions, selected = {}, set(), [], []
    for row in development:
        reasons, proof = [], {}
        details = row.get("qualification", {})
        if row["status"] not in ACCEPTED:
            reasons.append("status_not_accepted")
        if crop == "maize" and row["source"] in EXCLUDED_MAIZE_SOURCES:
            reasons.append("source_excluded")
        checks = details.get("trainable_checks")
        if not isinstance(checks, dict) or any(checks.get(key) is not True for key in CHECKS):
            reasons.append("quality_or_label_checks_missing")
        if details.get("votes_oppose") != 0 or type(details.get("votes_oppose")) is not int:
            reasons.append("unresolved_opposition")
        if details.get("label_evidence_level") not in LABEL_EVIDENCE:
            reasons.append("label_evidence_missing")
        item = rights["items"].get(row["source"])
        if item is None or not covers(item[LOCAL_ANALYSIS], RESEARCH_SCOPES) or any(
                problem["source"] == row["source"] for problem in rights["problems"]):
            reasons.append("rights_unverified")
        reference = details.get("review_ref")
        try:
            relative, sample = reference.split("#")
            path = (root / relative).resolve()
            if (Path(relative).is_absolute() or not path.is_relative_to(root) or not path.is_file()
                    or sample != row["sample_id"]):
                raise ValueError("invalid review reference")
            if relative not in cache:
                data = path.read_bytes()
                records = [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]
                cache[relative] = (hashlib.sha256(data).hexdigest(), records)
            content_hash, records = cache[relative]
            matching = [record for record in records if record.get("sample_id") == sample]
            if len(matching) != 1:
                raise ValueError("review record missing or ambiguous")
            reviewed = matching[0]
            if any(reviewed.get(key) != row[key] for key in ("sha256", "label")) \
                    or reviewed.get("source") != row["source"] or reviewed.get("final_status") != row["status"] \
                    or reviewed.get("votes_oppose") != details.get("votes_oppose") \
                    or reviewed.get("label_evidence_level") != details.get("label_evidence_level"):
                raise ValueError("review identity conflicts with manifest")
            evidence = reviewed.get("source_files")
            if not isinstance(evidence, dict) or not evidence:
                raise ValueError("review has no evidence files")
            from .source_rights import evidence_file

            for entry in evidence.values():
                key = digest(entry)
                if key not in evidence_cache:
                    evidence_file(root, entry)
                    evidence_cache.add(key)
            proof = {"path": relative, "file_sha256": content_hash, "record_sha256": digest(reviewed),
                     "evidence": evidence}
        except (ValueError, OSError, TypeError, AttributeError):
            reasons.append("review_evidence_missing_or_conflicting")
        if not reasons:
            selected.append(row)
        decisions.append({"sample_id": row["sample_id"], "sha256": row["sha256"], "label": row["label"],
                          "source": row["source"], "original_usage": "dev", "status": row["status"],
                          "exposure_history": details.get("exposure_history"),
                          "exposure_flags": details.get("exposure_flags"),
                          "included": not reasons, "reasons": reasons, "proof": proof})
    missing = [label for label in labels if not any(row["label"] == label for row in selected)]
    binding = {"rows": decisions, "selected_sample_ids": sorted(row["sample_id"] for row in selected),
               "rights_identity": rights["identity"], "missing_labels": missing}
    return selected, {**binding, "denominator_sha256": digest(binding), "original_rows": len(development),
                      "selected_rows": len(selected), "excluded_rows": len(development) - len(selected),
                      "ok": bool(selected) and not missing}


def require_development(checked):
    if not checked["plan"]["development_eligibility"]["ok"]:
        raise PermissionError("开发集资格不足：没有有效开发集或缺少目标类别，不能导出、签发或执行正式对照")
