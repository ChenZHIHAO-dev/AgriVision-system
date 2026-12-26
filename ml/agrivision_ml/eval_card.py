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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True)
    parser.add_argument("--observations", required=True)
    parser.add_argument("--evidence-root")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    observations = json.loads(Path(args.observations).read_text(encoding="utf-8"))
    card = make_eval_card(suite, observations, evidence_root=args.evidence_root)
    output = Path(args.output)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(card, stream, ensure_ascii=False, indent=2)
    return 0 if card["functional_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
