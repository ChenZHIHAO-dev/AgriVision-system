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


def research_fixture(tmp_path, *, quality_changes=None, check_changes=None):
    """Synthetic receipts test policy mechanics, never attest live project state."""
    facts = {
        "obsolete_optimization": {"active": False},
        "training_recipe": {"training_active": True, "backbone_frozen_only": False,
                            "strong_augmentation": True, "direction_aligned": True},
        "execution_efficiency": {"ready_task": True, "reasonable_blocker": False,
            "input_bottleneck": False, "single_threaded_image_io": False, "rehash_each_epoch": False,
            "gpu_samples": [{"at_seconds": i * 60, "idle": False, "utilization_percent": 60, "memory_used_bytes": 1024} for i in range(16)]},
        "role_boundary": {"astra_execution": False, "astra_large_logs": False, "astra_long_tables": False},
        "reporting_scope": {"dev_reported": True, "confidence_distribution_reported": True,
                            "independent_external_status": "measured_independent"},
        "resource_downgrade": {"resource_forced_downgrade": False},
    }
    for name, changes in (check_changes or {}).items():
        facts[name].update(changes)
    quality = {"requested_level": "L2", "l1_data_evidence_complete": True, "safety_checks_passed": True,
               "major_quality_regression": False, "independent_external_passed": True,
               "missing_required_evidence": [], "same_task_quality_passed": True,
               "weakest_class_passed": True, "ood_passed": True, "real_capture_passed": True}
    quality.update(quality_changes or {})
    identity = {name: char * 64 for name, char in zip(
        ("dataset_sha256", "roles_sha256", "labels_sha256", "recipe_sha256", "code_sha256"), "abcde")}
    execution_digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    quality["execution_identity_sha256"] = execution_digest
    approval = write_receipt(tmp_path, "pm-approval.json", {
        "schema": "agrivision-limited-l1-approval/1", "approved": True, "signed_by_role": "PM",
        "execution_identity_sha256": execution_digest, "sole_missing_evidence": "independent_external",
        "limited_use": quality.get("limited_use"), "stop_condition": quality.get("stop_condition")})
    quality["pm_approval_identity_sha256"] = approval["sha256"]
    review = {"operator_receipt_sha256": "a" * 64, "pm_receipt_sha256": "b" * 64,
              "gemini_receipt_sha256": "c" * 64, "decision": "continue", "owner_decisions": [],
              "next_priority_action": "synthetic next action", "next_action_owner": "fixture operator",
              "gemini_four_questions": {k: "synthetic evidence only" for k in (
                  "real_capture", "external_gain_and_leverage", "decoupled_compute_and_zero_preselection",
                  "efficiency_and_next_decision")}}
    state = {"schema_version": 1, "scope": "research-checkpoint",
             "execution_identity": identity, "pm_limited_l1_approval": approval,
             "checks": {name: write_receipt(tmp_path, name + ".json", value) for name, value in facts.items()},
             "quality": write_receipt(tmp_path, "quality.json", quality),
             "review_summary": write_receipt(tmp_path, "review.json", review),
             "preflight": {name: write_receipt(tmp_path, name + "-preflight.json",
                           {"checked": True, "observed_at": "synthetic-time", "identity_sha256": "d" * 64})
                           for name in ("e2e_progress", "gpu", "git_merge", "public_service", "master_manifest", "independent_external")}}
    return state


@pytest.mark.parametrize("latency", [20, 4000, None])
def test_research_quality_independent_of_performance(tmp_path, latency):
    state = research_fixture(tmp_path)
    state["performance"] = {"cpu_p95_ms": latency}
    card = module.make_research_checkpoint(state, evidence_root=tmp_path)
    assert card["status"] == "green" and card["quality_recommendation"] == "L2_REVIEW_READY"
    assert card["performance_advisory"]["cpu_p95_ms"] == latency
    assert not card["admission_issued"] and not card["quality_promotion_authorized"]


def test_quality_decline_still_holds_when_latency_improves(tmp_path):
    state = research_fixture(tmp_path, quality_changes={"major_quality_regression": True})
    state["performance"] = {"cpu_p95_ms": 1}
    assert module.make_research_checkpoint(state, evidence_root=tmp_path)["quality_recommendation"] == "HOLD"


def test_only_missing_external_can_receive_limited_l1(tmp_path):
    limits = {"independent_external_passed": None, "missing_required_evidence": ["independent_external"],
              "pm_limited_l1_approved": True, "pm_approval_identity_sha256": "e" * 64,
              "limited_use": "local research only", "stop_condition": "identity or protected roles change"}
    state = research_fixture(tmp_path, quality_changes=limits,
        check_changes={"reporting_scope": {"independent_external_status": "missing_explicit"}})
    card = module.make_research_checkpoint(state, evidence_root=tmp_path)
    assert card["quality_recommendation"] == "LIMITED_L1_LOCAL_RESEARCH_ONLY"
    assert not card["quality_promotion_authorized"] and not card["production_authorized"]
    for extra in ({"l1_data_evidence_complete": False}, {"pm_limited_l1_approved": False},
                  {"missing_required_evidence": ["independent_external", "parent_sha"]},
                  {"independent_external_passed": False}):
        state = research_fixture(tmp_path, quality_changes={**limits, **extra})
        assert module.make_research_checkpoint(state, evidence_root=tmp_path)["quality_recommendation"] == "HOLD"


@pytest.mark.parametrize("ready,blocked,minutes,red", [(True, False, 15, True), (True, False, 14, False),
    (False, False, 15, False), (True, True, 15, False)])
def test_gpu_idle_requires_ready_unblocked_and_continuous_fifteen_minutes(tmp_path, ready, blocked, minutes, red):
    state = research_fixture(tmp_path, check_changes={"execution_efficiency": {
        "ready_task": ready, "reasonable_blocker": blocked,
        "gpu_samples": [{"at_seconds": i * 60, "idle": True, "utilization_percent": 0, "memory_used_bytes": 0} for i in range(minutes + 1)]}})
    card = module.make_research_checkpoint(state, evidence_root=tmp_path)
    assert (card["checks"][2]["status"] == "red") is red


def test_sparse_idle_samples_and_missing_evidence_are_not_green(tmp_path):
    state = research_fixture(tmp_path, check_changes={"execution_efficiency": {
        "gpu_samples": [{"at_seconds": 0, "idle": True, "utilization_percent": 0, "memory_used_bytes": 0}, {"at_seconds": 900, "idle": True, "utilization_percent": 0, "memory_used_bytes": 0}]}})
    assert module.make_research_checkpoint(state, evidence_root=tmp_path)["status"] == "unknown"
    state = research_fixture(tmp_path)
    del state["checks"]["resource_downgrade"]
    del state["preflight"]["master_manifest"]
    card = module.make_research_checkpoint(state, evidence_root=tmp_path)
    assert card["status"] == "unknown" and "master_manifest" in card["missing_preflight_evidence"]


@pytest.mark.parametrize("name,changes", [
    ("obsolete_optimization", {"active": True}),
    ("training_recipe", {"backbone_frozen_only": True}),
    ("training_recipe", {"strong_augmentation": False}),
    ("training_recipe", {"direction_aligned": False}),
    ("execution_efficiency", {"input_bottleneck": True, "rehash_each_epoch": True}),
    ("role_boundary", {"astra_large_logs": True}),
    ("reporting_scope", {"independent_external_status": "omitted"}),
    ("reporting_scope", {"confidence_distribution_reported": False}),
    ("resource_downgrade", {"resource_forced_downgrade": True}),
])
def test_red_lights_target_only_violating_action_and_resource_forces_a100(tmp_path, name, changes):
    state = research_fixture(tmp_path, check_changes={name: changes})
    card = module.make_research_checkpoint(state, evidence_root=tmp_path)
    assert card["status"] == "red" and len(card["continue_prohibited_actions"]) == 1
    assert "unrelated lines" in card["stop_scope"]
    if name == "resource_downgrade":
        assert card["a100_request"]["title"] == "A100大算力申请卡"
        assert card["a100_request"]["owner_approval_required"] and not card["a100_request"]["rental_authorized"]
    else:
        assert card["a100_request"] is None


def test_tampered_receipt_or_missing_four_questions_cannot_be_green(tmp_path):
    state = research_fixture(tmp_path)
    (tmp_path / "quality.json").write_text("{}")
    assert module.make_research_checkpoint(state, evidence_root=tmp_path)["quality_recommendation"] == "HOLD"
    state = research_fixture(tmp_path)
    del state["review_summary"]
    assert "review_summary" in module.make_research_checkpoint(state, evidence_root=tmp_path)["missing_preflight_evidence"]


def test_gemini_stop_is_scoped_and_blocks_only_affected_action(tmp_path):
    state = research_fixture(tmp_path)
    review = json.loads((tmp_path / 'review.json').read_text())
    review.update(decision='stop', affected_action='synthetic violating action')
    state['review_summary'] = write_receipt(tmp_path, 'review.json', review)
    card = module.make_research_checkpoint(state, evidence_root=tmp_path)
    assert card['status'] == 'red' and card['review_decision'] == 'stop'
    assert card['continue_prohibited_actions'] == ['synthetic violating action']


@pytest.mark.parametrize('mismatch', ['current_plan', 'quality_receipt', 'pm_receipt', 'missing_pm', 'different_use',
                                    'missing_identity', 'missing_quality_identity', 'missing_pm_identity'])
def test_limited_l1_rejects_different_plan_quality_or_pm_authorization(tmp_path, mismatch):
    limits = {'independent_external_passed': None, 'missing_required_evidence': ['independent_external'],
              'pm_limited_l1_approved': True, 'limited_use': 'local research', 'stop_condition': 'identity changes'}
    state = research_fixture(tmp_path, quality_changes=limits)
    if mismatch == 'current_plan':
        state['execution_identity']['recipe_sha256'] = 'f' * 64
    elif mismatch == 'missing_identity':
        del state['execution_identity']
    elif mismatch == 'quality_receipt':
        value = json.loads((tmp_path / 'quality.json').read_text())
        value['execution_identity_sha256'] = 'f' * 64
        state['quality'] = write_receipt(tmp_path, 'quality.json', value)
    elif mismatch == 'missing_quality_identity':
        value = json.loads((tmp_path / 'quality.json').read_text())
        del value['execution_identity_sha256']
        state['quality'] = write_receipt(tmp_path, 'quality.json', value)
    elif mismatch == 'missing_pm':
        del state['pm_limited_l1_approval']
    else:
        value = json.loads((tmp_path / 'pm-approval.json').read_text())
        if mismatch == 'missing_pm_identity':
            del value['execution_identity_sha256']
        elif mismatch == 'pm_receipt':
            value['execution_identity_sha256'] = 'f' * 64
        else:
            value['limited_use'] = 'different authorized use'
        state['pm_limited_l1_approval'] = write_receipt(tmp_path, 'pm-approval.json', value)
        quality = json.loads((tmp_path / 'quality.json').read_text())
        quality['pm_approval_identity_sha256'] = state['pm_limited_l1_approval']['sha256']
        state['quality'] = write_receipt(tmp_path, 'quality.json', quality)
    card = module.make_research_checkpoint(state, evidence_root=tmp_path)
    assert card['quality_recommendation'] == 'HOLD' and card['status'] != 'green'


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
