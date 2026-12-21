"""受控入口与只读诊断共用的逐行开发资格；不改清单、不读图片、不签发。"""
import hashlib
import json
from pathlib import Path

from .source_rights import LOCAL_ANALYSIS, RESEARCH_SCOPES, covers, digest, source_rights


ACCEPTED = ("accepted_proxy", "verified")
CHECKS = ("quality_ok", "review_evidence_sufficient", "review_rule_passed", "no_unresolved_opposition",
          "no_unresolved_conflict", "label_in_class_table", "organ_matches")
LABEL_EVIDENCE = ("machine_blind_vote_proxy", "expert_verified", "verified")
EXCLUDED_MAIZE_SOURCES = ("plantwild", "plantwild_v1", "leafnet2-main")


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
