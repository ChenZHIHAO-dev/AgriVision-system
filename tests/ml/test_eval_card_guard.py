import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[2] / "ml/agrivision_ml/eval_card.py"
spec = importlib.util.spec_from_file_location("eval_candidate", MODULE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def suite(*cases):
    return {"schema_version": 2, "id": "unit-fixtures-only", "scope": "functional-only", "required_cases": list(cases)}


def unit_case():
    return {"id": "unit_case", "evidence_kind": "unit-check"}


def observation(key="unit_case", **extra):
    return {"case_id": key, "passed": True, "evidence_type": "synthetic", "evidence": "unit-test fixture", **extra}


def write_receipt(tmp_path, name, value):
    path = tmp_path / name
    path.write_text(json.dumps(value), encoding="utf-8")
    return {"file": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def model_fixture(tmp_path):
    receipt = write_receipt(tmp_path, "synthetic-unit-load.json", [{"bundle": "tomato", "version": "fixture-v1",
        "model_version": "fixture-v1", "status": "uncertain", "device": "cpu", "seconds": 0.01, "input": "synthetic tensor"}])
    bundle = write_receipt(tmp_path, "synthetic-unit-bundle.json", {"schema_version": 2, "kind": "ModelBundle",
        "metadata": {"version": "fixture-v1"}, "artifacts": {"weights": {"sha256": "a" * 64}}})
    case = {"id": "tomato_real_load", "evidence_kind": "model-load", "bundle": "tomato",
            "receipt": receipt, "bundle_identity": bundle}
    obs = observation(case["id"], evidence_type="real-model-load", evidence={**receipt, "bundle_identity": bundle})
    return case, obs


def vision_fixture(tmp_path, **extra):
    # Generated fixtures test validation only; these are never exported as real run evidence.
    value = {"upload_status": 201, "vision_status": 201, "sample": {"name": "radish", "sha256": "b" * 64},
             "vision": {"vision_auxiliary": True, "is_diagnosis": False, "provider_response_id": "unit-fixture-only",
                        "model": "fixture-model", "provider": "fixture-vision", "text": "测试夹具，非确诊。",
                        "vision_input": {"metadata_removed": True, "sha256": "c" * 64, "bytes": 123}}, **extra}
    declaration = write_receipt(tmp_path, "synthetic-unit-vision.json", value)
    case = {"id": "radish_real_vision", "evidence_kind": "vision", "sample_name": "radish",
            "model": "fixture-model", "provider": "fixture-vision", "receipt": declaration}
    return case, observation(case["id"], evidence_type="real-vision", evidence=declaration), value


@pytest.mark.parametrize("version", [None, 1, True, "2", 3])
def test_explicit_version_required(version):
    value = suite(unit_case())
    value["schema_version"] = version
    with pytest.raises(ValueError):
        module.make_eval_card(value, [observation()])


def test_empty_or_duplicate_required_cases_do_not_pass():
    for value in [suite(), suite(unit_case(), unit_case())]:
        with pytest.raises(ValueError):
            module.make_eval_card(value, [])


@pytest.mark.parametrize("key", ["", " ", None, True])
def test_invalid_case_ids(key):
    with pytest.raises(ValueError):
        module.make_eval_card(suite({"id": key, "evidence_kind": "unit-check"}), [])


def test_unknown_duplicate_and_ambiguous_observations_rejected():
    for observations in [[observation("unknown")], [observation(), observation()], [observation(passed=1)]]:
        with pytest.raises(ValueError):
            module.make_eval_card(suite(unit_case()), observations)


def test_missing_failed_or_empty_evidence_cannot_pass():
    for observations in [[], [observation(passed=False)], [observation(evidence="")], [observation(evidence={})],
                         [observation(evidence_type="unknown")]]:
        card = module.make_eval_card(suite(unit_case()), observations)
        assert card["functional_status"] == "FAIL" and card["functional_pass"] is False


def test_synthetic_pass_cannot_become_quality_acceptance():
    card = module.make_eval_card(suite(unit_case()), [observation()])
    assert card["schema_version"] == 2 and card["functional_status"] == "PASS"
    assert card["quality_gate_passed"] is False and card["field_verified"] is False
    assert card["scientific_metrics"] is None


@pytest.mark.parametrize("key", ["tomato_real_load", "radish_real_vision", "authenticated_live"])
def test_real_case_cannot_be_demoted_in_suite(key):
    with pytest.raises(ValueError, match="demoted"):
        module.make_eval_card(suite({"id": key, "evidence_kind": "unit-check"}), [observation(key)])


def test_actual_load_kind_is_separate_from_synthetic_image_truth(tmp_path):
    case, obs = model_fixture(tmp_path)
    card = module.make_eval_card(suite(case), [obs], evidence_root=tmp_path)
    assert card["functional_pass"] is True
    assert card["checked_evidence"][0]["verified_facts"]["image_truth_claim"] is False
    assert not module.make_eval_card(suite(case), [{**obs, "evidence_type": "synthetic"}], evidence_root=tmp_path)["functional_pass"]


def test_model_version_and_checkpoint_identity_must_match(tmp_path):
    case, obs = model_fixture(tmp_path)
    broken = copy.deepcopy(case)
    broken["bundle"] = "maize"
    assert not module.make_eval_card(suite(broken), [obs], evidence_root=tmp_path)["functional_pass"]
    assert not module.make_eval_card(suite(case), [obs])["functional_pass"]


def test_frozen_receipt_identity_blocks_replacement_and_hash_tampering(tmp_path):
    case, obs, _ = vision_fixture(tmp_path)
    assert module.make_eval_card(suite(case), [obs], evidence_root=tmp_path)["functional_pass"]
    assert not module.make_eval_card(suite(case), [{**obs, "evidence": {**obs["evidence"], "sha256": "d"*64}}], evidence_root=tmp_path)["functional_pass"]
    (tmp_path / obs["evidence"]["file"]).write_text("{}")
    assert not module.make_eval_card(suite(case), [obs], evidence_root=tmp_path)["functional_pass"]


@pytest.mark.parametrize("mutation", ["http_error", "text_fallback", "wrong_sample", "no_image", "wrong_model", "float_status"])
def test_failed_or_nonvisual_receipts_never_pass(tmp_path, mutation):
    case, obs, value = vision_fixture(tmp_path)
    if mutation == "http_error":
        value["vision_status"] = 502
    elif mutation == "text_fallback":
        value["vision"]["vision_auxiliary"] = False
    elif mutation == "wrong_sample":
        value["sample"]["name"] = "carrot"
    elif mutation == "no_image":
        value["vision"]["vision_input"] = {}
    elif mutation == "wrong_model":
        value["vision"]["model"] = "text-only-fallback"
    else:
        value["vision_status"] = 201.0
    declaration = write_receipt(tmp_path, obs["evidence"]["file"], value)
    case["receipt"] = declaration
    obs["evidence"] = declaration
    card = module.make_eval_card(suite(case), [obs], evidence_root=tmp_path)
    assert card["functional_pass"] is False


def test_synthetic_type_cannot_satisfy_a_visual_requirement(tmp_path):
    case, obs, _ = vision_fixture(tmp_path)
    assert not module.make_eval_card(suite(case), [{**obs, "evidence_type": "synthetic"}], evidence_root=tmp_path)["functional_pass"]


def test_unstructured_api_claims_and_receipt_escape_fail(tmp_path):
    declaration = write_receipt(tmp_path, "meta.json", {"models": []})
    case = {"id": "authenticated_live", "evidence_kind": "api-functional", "receipt": declaration,
            "source_snapshot_sha256": "e"*64}
    obs = observation(case["id"], evidence_type="real-functional", evidence=declaration)
    assert not module.make_eval_card(suite(case), [obs], evidence_root=tmp_path)["functional_pass"]
    case["receipt"] = obs["evidence"] = {"file": "../outside.json", "sha256": "a"*64}
    assert not module.make_eval_card(suite(case), [obs], evidence_root=tmp_path)["functional_pass"]
